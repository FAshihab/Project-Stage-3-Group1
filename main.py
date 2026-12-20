# ARTI 503 - Parallel Architecture and Programming
# Group 1 - Final Project
# Parallel Satellite Image Analysis for Burned Area Detection

import os

# Limit internal CPU threads
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
import datetime
import glob
import json
import platform
import re
import statistics
import subprocess
import sys
import time
import multiprocessing as mp
from pathlib import Path

import numpy as np
import tifffile
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

MASK_BURNED_THRESHOLD = 37
N_BANDS = 12

STAGES = ["load", "preprocess", "inference", "postprocess", "save"]

DATE_RE = re.compile(r"sentinel2_(\d{4}-\d{2}-\d{2})\.tiff$")
 

def find_acquisitions(data_dir, selection=None):
    found = []
    names = selection if selection else sorted(os.listdir(data_dir))

    for name in names:
        folder = os.path.join(data_dir, name)

        if not os.path.isdir(folder):
            if selection:
                sys.exit(f"Selected acquisition '{name}' was not found in {data_dir}")
            continue

        mask_path = os.path.join(folder, f"{name}_mask.tiff")

        s2_files = [
            f for f in glob.glob(os.path.join(folder, "sentinel2_*.tiff"))
            if DATE_RE.search(os.path.basename(f))
        ]

        if selection and not (os.path.exists(mask_path) and s2_files):
            sys.exit(f"Selected acquisition '{name}' is missing its mask or Sentinel-2 image")

        if os.path.exists(mask_path) and s2_files:
            post = max(
                s2_files,
                key=lambda f: DATE_RE.search(os.path.basename(f)).group(1)
            )

            found.append({
                "name": name,
                "image": post,
                "mask": mask_path
            })

    return found


def load_stage(acq):
    image = tifffile.imread(acq["image"]).astype(np.float32)
    mask = tifffile.imread(acq["mask"])

    if mask.ndim == 3:
        mask = mask[..., 0]

    return image, mask

 
def preprocess_stage(image):
    # Apply validity mask and keep 12 bands
    if image.shape[-1] > N_BANDS:
        invalid = image[..., -1] == 0
        image = image[..., :N_BANDS].copy()
        image[invalid] = 0
    else:
        image = image[..., :N_BANDS]

    # Convert reflectance to [0, 1]
    if image.max() > 1.5:
        image = image / 10000.0
    image = np.clip(image, 0.0, 1.0)

    # Normalization
    image = (image - 0.5) / 0.5

    # Padding to multiples of 16
    h, w = image.shape[:2]
    pad_h, pad_w = (-h) % 16, (-w) % 16
    image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

    # Convert image to PyTorch tensor
    tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0)

    return tensor, (h, w)

 
def inference_stage(model, tensor):
    # PART 1: preserve Stage 1 tensor layout for fair comparison.

    with torch.no_grad():
        logits = model(tensor)

    return logits

 
def postprocess_stage(logits, original_hw, ref_mask, pixel_size_m):
    h, w = original_hw

    pred = logits.argmax(dim=1)[0, :h, :w].numpy().astype(np.uint8)
    ref = (ref_mask[:h, :w] >= MASK_BURNED_THRESHOLD).astype(np.uint8)

    burned_pixels = int(pred.sum())
    area_km2 = burned_pixels * pixel_size_m ** 2 / 1e6

    inter = int(np.logical_and(pred, ref).sum())
    union = int(np.logical_or(pred, ref).sum())
    total = int(pred.sum() + ref.sum())

    iou = inter / union if union else 1.0
    dice = 2 * inter / total if total else 1.0

    return pred, {
        "burned_pixels": burned_pixels,
        "burned_area_km2": area_km2,
        "iou": iou,
        "dice": dice
    }
 
def save_stage(pred, out_dir, name):
    tifffile.imwrite(os.path.join(out_dir, f"{name}_pred.tiff"), pred * 255)

    

def process_acquisition(model, acq, out_dir, pixel_size_m):
    """Run the full pipeline on one acquisition and time each stage."""
    t = {}

    # PART 2: Track acquisition execution
    worker_pid = os.getpid()
    task_start = time.perf_counter()

    s = time.perf_counter()
    image, ref_mask = load_stage(acq)
    t["load"] = time.perf_counter() - s

    s = time.perf_counter()
    tensor, hw = preprocess_stage(image)
    t["preprocess"] = time.perf_counter() - s

    s = time.perf_counter()
    logits = inference_stage(model, tensor)
    t["inference"] = time.perf_counter() - s

    s = time.perf_counter()
    pred, metrics = postprocess_stage(logits, hw, ref_mask, pixel_size_m)
    t["postprocess"] = time.perf_counter() - s

    s = time.perf_counter()
    save_stage(pred, out_dir, acq["name"])
    t["save"] = time.perf_counter() - s

    metrics.update({"height": hw[0], "width": hw[1]})

    # PART 2: Return task distribution information
    metrics.update({
        "worker_pid": worker_pid,
        "task_start": task_start,
        "task_end": time.perf_counter()
    })

    return t, metrics




def build_model(repo_dir, weights):
    sys.path.insert(0, os.path.abspath(repo_dir))
    from neural_net.unet import UNet

    torch.manual_seed(0)
    model = UNet(n_channels=N_BANDS, n_classes=2, act="relu")

    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    else:
        print("WARNING: no --weights given, using random weights. Timing is "
              "still valid (same computation), but IoU/Dice are meaningless.")

    model.eval()
    # PART 1: keep the original Stage 1 model memory format.

    return model



# ===== PART 1: multiprocessing worker structure =====
# Each process owns an independent model with the same seed/weights.
# Never pass the full image, model, or prediction mask through the task queue.
_worker_model = None

def init_worker(repo_dir, weights, threads):
    global _worker_model

    torch.set_num_threads(threads)
    _worker_model = build_model(repo_dir, weights)


def parallel_worker(task):
    acq, out_dir, pixel_size_m = task

    if _worker_model is None:
        raise RuntimeError("Worker model was not initialized")

    return process_acquisition(
        _worker_model, acq, out_dir, pixel_size_m
    )



def cpu_info():
    model = platform.processor() or "unknown"

    try:
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        model = line.split(":", 1)[1].strip()
                        break

        elif sys.platform == "darwin":
            model = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True).strip()

        elif sys.platform.startswith("win"):
            out = subprocess.check_output(
                ["wmic", "cpu", "get", "Name"], text=True)
            model = [l.strip() for l in out.splitlines()
                     if l.strip()][1]

    except Exception:
        pass

    info = {
        "cpu_model": model,
        "logical_cores": os.cpu_count(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "torch": torch.__version__
    }

    try:
        import psutil
        info["physical_cores"] = psutil.cpu_count(logical=False)
        freq = psutil.cpu_freq()
        info["max_freq_mhz"] = round(freq.max) if freq and freq.max else None
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)

    except ImportError:
        pass

    return info



def run_sequential(model, acquisitions, out_dir, pixel_size_m):
    os.makedirs(out_dir, exist_ok=True)

    results = []
    stage_totals = {stage: 0.0 for stage in STAGES}

    start = time.perf_counter()

    for acq in acquisitions:
        timings, metrics = process_acquisition(
            model, acq, out_dir, pixel_size_m
        )

        results.append({
            "acquisition": acq["name"],
            **metrics,
            **timings
        })

        for stage in STAGES:
            stage_totals[stage] += timings[stage]

    total_time = time.perf_counter() - start

    return total_time, stage_totals, results




def run_parallel(pool, acquisitions, out_dir, pixel_size_m):
    os.makedirs(out_dir, exist_ok=True)

    results = []
    stage_totals = {stage: 0.0 for stage in STAGES}

    # PART 2: Validate independent acquisition tasks
    names = [acq["name"] for acq in acquisitions]

    if len(names) != len(set(names)):
        raise ValueError("Duplicate acquisition tasks detected.")

    for acq in acquisitions:
        if not os.path.isfile(acq["image"]):
            raise FileNotFoundError(acq["image"])

        if not os.path.isfile(acq["mask"]):
            raise FileNotFoundError(acq["mask"])

    # Each task receives its own acquisition files
    tasks = [
        (acq, out_dir, pixel_size_m)
        for acq in acquisitions
    ]

    start = time.perf_counter()

    # PART 1: one complete acquisition per task; chunksize=1 improves
    # scheduling when image sizes differ. map waits for all tasks and
    # preserves their input order for the parent's reduction.
    worker_results = pool.map(parallel_worker, tasks, chunksize=1)

    for acq, (timings, metrics) in zip(acquisitions, worker_results):

        results.append({
            "acquisition": acq["name"],
            **metrics,
            **timings
        })

        for stage in STAGES:
            stage_totals[stage] += timings[stage]

    total_time = time.perf_counter() - start

    return total_time, stage_totals, results




def add_burned_pixels(total, pixels, steps):
    base, remainder = divmod(pixels, steps)

    for i in range(steps):
        increment = base + (1 if i < remainder else 0)

        # Unsynchronized shared update
        current = total.value
        time.sleep(0.00001)
        total.value = current + increment


def run_race_condition(pixels, steps=1000):
    ctx = mp.get_context("spawn")

    total = ctx.Value("q", 0, lock=False)

    workers = [
        ctx.Process(
            target=add_burned_pixels,
            args=(total, value, steps)
        )
        for value in pixels
    ]

    start = time.perf_counter()

    for worker in workers:
        worker.start()

    for worker in workers:
        worker.join()

    elapsed = time.perf_counter() - start
    expected = sum(pixels)

    print("Expected total:", expected)
    print("Actual total:", total.value)
    print("Lost pixels:", expected - total.value)
    print(f"Execution time: {elapsed:.4f} seconds")

    return expected, total.value, elapsed



def add_burned_pixels_locked(total, pixels, steps):
    base, remainder = divmod(pixels, steps)

    for i in range(steps):
        increment = base + (1 if i < remainder else 0)

        # Lock-based synchronized update
        with total.get_lock():
            current = total.value
            time.sleep(0.00001)
            total.value = current + increment


def run_lock_based(pixels, steps=1000):
    ctx = mp.get_context("spawn")

    total = ctx.Value("q", 0, lock=True)

    workers = [
        ctx.Process(
            target=add_burned_pixels_locked,
            args=(total, value, steps)
        )
        for value in pixels
    ]

    start = time.perf_counter()

    for worker in workers:
        worker.start()

    for worker in workers:
        worker.join()

    elapsed = time.perf_counter() - start
    expected = sum(pixels)

    print("Expected total:", expected)
    print("Actual total:", total.value)
    print("Lost pixels:", expected - total.value)
    print(f"Execution time: {elapsed:.4f} seconds")

    return expected, total.value, elapsed

 
def calculate_local_total(pixels, steps):
    base, remainder = divmod(pixels, steps)
    local_total = 0

    for i in range(steps):
        increment = base + (1 if i < remainder else 0)
        local_total += increment

    return local_total


def run_reduction(burned_pixels, steps=1000, processes=2):
    ctx = mp.get_context("spawn")
    start = time.perf_counter()

    with ctx.Pool(processes=processes) as pool:
        partial_results = pool.starmap(
            calculate_local_total,
            [(pixels, steps) for pixels in burned_pixels]
        )

    actual_total = sum(partial_results)
    expected_total = sum(burned_pixels)
    elapsed = time.perf_counter() - start

    print("Partial results:", partial_results)
    print("Expected total:", expected_total)
    print("Actual total:", actual_total)
    print("Correct result:", actual_total == expected_total)
    print(f"Execution time: {elapsed:.4f} seconds")

    return expected_total, actual_total, elapsed

 
def benchmark_synchronization(pixels, repeats=10, out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)

    versions = [
        ("Unsynchronized", run_race_condition),
        ("Lock-based", run_lock_based)
    ]

    rows = []

    for name, function in versions:
        for r in range(1, repeats + 1):

            expected, actual, elapsed = function(pixels)

            lost = expected - actual

            rows.append({
                "version": name,
                "run": r,
                "processes": len(pixels),
                "expected": expected,
                "actual": actual,
                "lost": lost,
                "loss_pct": round(100 * lost / expected, 2) if expected else 0,
                "time_s": elapsed
            })

    csv_path = os.path.join(out_dir, "member5_results.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    mean_times = {}

    for name, _ in versions:
        selected = [row for row in rows if row["version"] == name]

        lost = [row["lost"] for row in selected]
        times = [row["time_s"] for row in selected]

        mean_times[name] = statistics.mean(times)

        correct = sum(value == 0 for value in lost)

        print(f"\n{name}")
        print(f"Average time: {mean_times[name]:.4f} seconds")
        print(f"Minimum lost pixels: {min(lost)}")
        print(f"Average lost pixels: {statistics.mean(lost):.0f}")
        print(f"Maximum lost pixels: {max(lost)}")
        print(f"Correct runs: {correct}/{repeats}")

    unsync_time = mean_times["Unsynchronized"]
    lock_time = mean_times["Lock-based"]

    overhead = ((lock_time - unsync_time) / unsync_time) * 100

    print(f"\nSynchronization overhead: {overhead:.2f}%")

    return rows

 
def partition_counts(counts, chunks_per_count):
    tasks = []

    for count in counts:
        base, remainder = divmod(count, chunks_per_count)
        tasks.extend(
            base + (i < remainder)
            for i in range(chunks_per_count)
        )

    return tasks


def benchmark_scalability(pixels, out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)

    process_counts = [1, 2, 4, 8]
    repeats = 3
    steps = 1000
    chunks_per_count = 8

    tasks = partition_counts(pixels, chunks_per_count)
    expected = sum(pixels)
    results = []

    ctx = mp.get_context("spawn")

    for processes in process_counts:
        for repeat in range(1, repeats + 1):

            start = time.perf_counter()

            with ctx.Pool(processes=processes) as pool:
                partial = pool.starmap(
                    calculate_local_total,
                    [(task, steps) for task in tasks]
                )

            total = sum(partial)
            elapsed = time.perf_counter() - start
            correct = total == expected

            results.append({
                "processes": processes,
                "run": repeat,
                "tasks": len(tasks),
                "expected_total": expected,
                "actual_total": total,
                "correct": correct,
                "execution_time_seconds": f"{elapsed:.6f}"
            })

            print(f"Processes={processes}, Run={repeat}, "
                  f"Time={elapsed:.6f}s, Correct={correct}")

            if not correct:
                raise ValueError("Incorrect reduction result")

    csv_path = os.path.join(
        out_dir, "member6_reduction_results.csv"
    )

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    return results


 
def calculate_performance(results, out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)

    process_counts = [1, 2, 4, 8]
    summary = []

    baseline_times = [
        float(row["execution_time_seconds"])
        for row in results
        if row["processes"] == 1
    ]

    baseline = statistics.mean(baseline_times)

    for p in process_counts:
        selected = [
            row for row in results
            if row["processes"] == p
        ]

        times = [
            float(row["execution_time_seconds"])
            for row in selected
        ]

        mean_time = statistics.mean(times)
        std_time = statistics.stdev(times) if len(times) > 1 else 0.0

        speedup = baseline / mean_time
        efficiency = (speedup / p) * 100

        correct_runs = sum(row["correct"] for row in selected)

        summary.append({
            "processes": p,
            "mean_time_s": round(mean_time, 6),
            "std_time_s": round(std_time, 6),
            "speedup": round(speedup, 4),
            "efficiency_pct": round(efficiency, 2),
            "correct_runs": correct_runs,
            "total_runs": len(selected)
        })

        print(f"\nProcesses: {p}")
        print(f"Mean time: {mean_time:.6f} seconds")
        print(f"Standard deviation: {std_time:.6f}")
        print(f"Speedup: {speedup:.4f}")
        print(f"Efficiency: {efficiency:.2f}%")
        print(f"Correct runs: {correct_runs}/{len(selected)}")

    csv_path = os.path.join(
        out_dir, "performance_summary.csv"
    )

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    return summary


 
# ===== Stage 3 integration: benchmark the same pipeline in both modes =====
def compare_prediction_masks(acquisitions, reference_dir, candidate_dir):
    """Compare generated masks, not predictions against ground truth."""
    rows = []
    for acq in acquisitions:
        filename = f"{acq['name']}_pred.tiff"
        ref = tifffile.imread(os.path.join(reference_dir, filename))
        pred = tifffile.imread(os.path.join(candidate_dir, filename))
        if ref.shape != pred.shape:
            rows.append({"acquisition": acq["name"], "exact_match": False,
                         "mask_iou": None, "mask_dice": None})
            continue
        a, b = ref != 0, pred != 0
        intersection = int(np.logical_and(a, b).sum())
        union = int(np.logical_or(a, b).sum())
        total = int(a.sum() + b.sum())
        rows.append({"acquisition": acq["name"],
                     "exact_match": bool(np.array_equal(ref, pred)),
                     "mask_iou": intersection / union if union else 1.0,
                     "mask_dice": 2 * intersection / total if total else 1.0})
    return rows


def write_rows(path, rows):
    if rows:
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def benchmark_unet(repo_dir, weights, acquisitions, pixel_size_m=10,
                   out_dir="results", sizes=(5, 10), repeats=3,
                   process_counts=(1, 2, 4, 8)):
    os.makedirs(out_dir, exist_ok=True)
    # Model format, seed, image order, pixel size and CPU threads match
    # between modes. Pool creation and warm-up are outside timed runs.
    ctx = mp.get_context("spawn")
    rows, checks, details, summary = [], [], [], []
    info = cpu_info()
    info.update({"torch_threads": 1, "sizes": list(sizes),
                 "process_counts_requested": list(process_counts),
                 "repeats": repeats, "pixel_size_m": pixel_size_m,
                 "weights": weights, "memory_format": "contiguous (Stage 1)",
                 "acquisition_order": [a["name"] for a in acquisitions],
                 "date": datetime.datetime.now().isoformat(timespec="seconds")})
    with open(os.path.join(out_dir, "unet_system_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    def record(mode, p, n, r, elapsed, stages, results, folder, reference):
        comparisons = compare_prediction_masks(acquisitions[:n], reference, folder)
        correct = all(c["exact_match"] for c in comparisons)
        rows.append({"mode": mode, "processes": p, "n_acquisitions": n,
                     "run": r, "total_s": elapsed, **stages, "correct": correct})
        for c in comparisons:
            checks.append({"mode": mode, "processes": p, "n_acquisitions": n,
                           "run": r, **c})
        for result in results:
            details.append({"mode": mode, "processes": p, "n_acquisitions": n,
                            "run": r, **result})
        print(f"{mode} N={n} P={p} run={r}: {elapsed:.4f}s, masks_match={correct}", flush=True)
        # Save completed experiments even if a later configuration fails.
        write_rows(os.path.join(out_dir, "unet_benchmark_results.csv"), rows)
        write_rows(os.path.join(out_dir, "unet_correctness.csv"), checks)
        write_rows(os.path.join(out_dir, "unet_per_acquisition.csv"), details)

    model = build_model(repo_dir, weights)
    for n in sizes:
        selected = acquisitions[:n]
        root = os.path.join(out_dir, f"n{n}")
        run_sequential(model, selected, os.path.join(root, "warmup_sequential"), pixel_size_m)
        reference = os.path.join(root, "sequential_run1")
        for r in range(1, repeats + 1):
            folder = os.path.join(root, f"sequential_run{r}")
            elapsed, stages, results = run_sequential(model, selected, folder, pixel_size_m)
            record("Sequential", 1, n, r, elapsed, stages, results, folder, reference)
    del model

    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    for n in sizes:
        selected = acquisitions[:n]
        root = os.path.join(out_dir, f"n{n}")
        reference = os.path.join(root, "sequential_run1")
        for p in process_counts:
            if p > n or p > available:
                print(f"Skipping N={n}, P={p}: exceeds workload or available logical CPUs.")
                continue
            print(f"Starting N={n}, P={p}; full-resolution images may require substantial RAM.", flush=True)
            with ctx.Pool(processes=p, initializer=init_worker,
                          initargs=(repo_dir, weights, 1)) as pool:
                run_parallel(pool, selected, os.path.join(root, f"warmup_parallel_p{p}"), pixel_size_m)
                for r in range(1, repeats + 1):
                    folder = os.path.join(root, f"parallel_p{p}_run{r}")
                    elapsed, stages, results = run_parallel(pool, selected, folder, pixel_size_m)
                    record("Parallel", p, n, r, elapsed, stages, results, folder, reference)

    for n in sizes:
        baseline = statistics.mean(row["total_s"] for row in rows
                                   if row["mode"] == "Sequential" and row["n_acquisitions"] == n)
        for row in rows:
            if row["n_acquisitions"] == n:
                row["speedup"] = baseline / row["total_s"]
                row["efficiency_pct"] = 100 * row["speedup"] / row["processes"]
        for mode, p in [("Sequential", 1)] + [("Parallel", p) for p in process_counts]:
            group = [row for row in rows if row["mode"] == mode and row["processes"] == p
                     and row["n_acquisitions"] == n]
            if not group:
                continue
            times = [row["total_s"] for row in group]
            avg = statistics.mean(times)
            speedup = baseline / avg
            summary.append({"mode": mode, "n_acquisitions": n, "processes": p,
                            "mean_time_s": avg, "std_time_s": statistics.stdev(times) if len(times) > 1 else 0,
                            "speedup": speedup, "efficiency_pct": 100 * speedup / p,
                            "correct_runs": sum(row["correct"] for row in group), "total_runs": len(group)})
    write_rows(os.path.join(out_dir, "unet_benchmark_results.csv"), rows)
    write_rows(os.path.join(out_dir, "unet_performance_summary.csv"), summary)
    return rows


def counter_worker(counter, iterations):
    for _ in range(iterations):
        current = counter.value
        time.sleep(0.00001)
        counter.value = current + 1


def run_shared_counter():
    ctx = mp.get_context("spawn")
    counter = ctx.Value("i", 0, lock=False)

    iterations = 1000
    expected = 2000

    workers = [
        ctx.Process(
            target=counter_worker,
            args=(counter, iterations)
        )
        for _ in range(2)
    ]

    start = time.perf_counter()

    for worker in workers:
        worker.start()

    for worker in workers:
        worker.join()

    elapsed = time.perf_counter() - start

    print("Expected counter:", expected)
    print("Actual counter:", counter.value)
    print("Lost updates:", expected - counter.value)
    print(f"Execution time: {elapsed:.4f} seconds")
 
def main():
    parser = argparse.ArgumentParser(
        description="Parallel Satellite Burned Area Detection"
    )

    parser.add_argument(
        "--mode",
        choices=[
            "race",
            "counter",
            "lock",
            "reduction",
            "sync",
            "scalability",
            "unet",
            "all"
        ],
        default="all"
    )

    parser.add_argument("--data-dir", type=str)
    parser.add_argument("--repo-dir", type=str)
    parser.add_argument("--weights", type=str)
    parser.add_argument("--selection", nargs="+")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--pixel-size", type=float, default=10)
    parser.add_argument("--sizes", default="5,10", help="comma-separated acquisition counts")
    parser.add_argument("--processes", default="1,2,4,8", help="comma-separated pool sizes")
    parser.add_argument("--repeats", type=int, default=3)

    args = parser.parse_args()

    # Recorded burned pixel counts
    pixels = [2192535, 2188512]

    os.makedirs(args.out_dir, exist_ok=True)

    print("\n===== SYSTEM INFORMATION =====")
    print(json.dumps(cpu_info(), indent=4))

    if args.mode in ["race", "all"]:
        print("\n===== RACE CONDITION =====")
        run_race_condition(pixels)

    if args.mode in ["counter", "all"]:
        print("\n===== SHARED COUNTER RACE CONDITION =====")
        run_shared_counter()

    if args.mode in ["lock", "all"]:
        print("\n===== LOCK-BASED SYNCHRONIZATION =====")
        run_lock_based(pixels)

    if args.mode in ["reduction", "all"]:
        print("\n===== REDUCTION-BASED SYNCHRONIZATION =====")
        run_reduction(pixels)

    if args.mode in ["sync", "all"]:
        print("\n===== SYNCHRONIZATION BENCHMARK =====")
        benchmark_synchronization(
            pixels, out_dir=args.out_dir
        )

    if args.mode in ["scalability", "all"]:
        print("\n===== SCALABILITY TESTING =====")

        results = benchmark_scalability(
            pixels, out_dir=args.out_dir
        )

        calculate_performance(
            results, out_dir=args.out_dir
        )

    if args.mode == "unet":
        if not args.data_dir or not args.repo_dir:
            parser.error("U-Net requires --data-dir and --repo-dir")

        acquisitions = find_acquisitions(args.data_dir, args.selection)

        if not acquisitions:
            parser.error("No acquisitions found")

        try:
            sizes = sorted(set(int(x) for x in args.sizes.split(",")))
            process_counts = sorted(set(int(x) for x in args.processes.split(",")))
        except ValueError:
            parser.error("--sizes and --processes must be comma-separated positive integers")
        if (not sizes or not process_counts or min(sizes) < 1 or min(process_counts) < 1
                or args.repeats < 1 or args.pixel_size <= 0):
            parser.error("sizes, processes, repeats and pixel-size must be positive")
        if max(sizes) > len(acquisitions):
            parser.error(f"Requested {max(sizes)} acquisitions but only {len(acquisitions)} were found")
        if len({a["name"] for a in acquisitions}) != len(acquisitions):
            parser.error("Duplicate acquisitions would overwrite masks")
        print("Selected acquisitions (in order):", [a["name"] for a in acquisitions[:max(sizes)]])
        print("\n===== U-NET BENCHMARK =====")

        benchmark_unet(
            args.repo_dir,
            args.weights,
            acquisitions,
            args.pixel_size,
            args.out_dir,
            sizes=sizes, repeats=args.repeats, process_counts=process_counts
        )

    print("\n===== EXECUTION COMPLETED =====")


if __name__ == "__main__":
    mp.freeze_support()
    main()
