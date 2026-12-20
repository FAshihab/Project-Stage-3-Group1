
import os
import csv
import argparse
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import tifffile

from main import (
    find_acquisitions,
    init_worker,
    run_parallel
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--repo-dir", required=True)
    parser.add_argument("--size", type=int, default=5)
    parser.add_argument("--processes", type=int, default=2)

    args = parser.parse_args()

    # Select the same acquisitions listed in Stage 1
    stage1_locations = [
        ("EMSR207", "MIRANDADOCORVO"),
        ("EMSR207", "LOUSA"),
        ("EMSR207", "AVELAR"),
        ("EMSR207", "PEDROGAOGRANDE"),
        ("EMSR207", "MADEIRA"),
        ("EMSR207", "ALVAIAZERE"),
        ("EMSR207", "CERNACHEDOBONJARDIM"),
        ("EMSR207", "ORVALHO"),
        ("EMSR209", "MOGUER"),
        ("EMSR209", "LOSCABEZUDOS")
    ]

    available = find_acquisitions(args.data_dir)
    selected = []

    for event, location in stage1_locations[:args.size]:

        matches = [
            acq for acq in available
            if event in acq["name"].upper()
            and location in "".join(
                c for c in acq["name"].upper()
                if c.isalnum()
            )
        ]

        if len(matches) != 1:
            raise ValueError(
                f"Cannot uniquely identify {event} {location}"
            )

        selected.append(matches[0])

    assert len(selected) == args.size

    print("\nSelected acquisitions:")

    for acq in selected:
        print(acq["name"])

    out_dir = Path(
        f"results_part2/n{args.size}_p{args.processes}"
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    # Create multiprocessing pool
    ctx = mp.get_context("spawn")

    with ctx.Pool(
        processes=args.processes,
        initializer=init_worker,
        initargs=(args.repo_dir, None, 1)
    ) as pool:

        elapsed, stages, results = run_parallel(
            pool,
            selected,
            str(out_dir),
            10
        )

    print("\n===== TASK DISTRIBUTION =====")

    for result in results:
        print(
            f"Acquisition: {result['acquisition']} | "
            f"Process ID: {result['worker_pid']} | "
            f"Duration: "
            f"{result['task_end'] - result['task_start']:.2f}s"
        )

    # Count tasks completed by each process
    distribution = Counter(
        result["worker_pid"] for result in results
    )

    print("\n===== WORKER SUMMARY =====")

    for pid, count in distribution.items():
        print(f"Process {pid}: {count} acquisition(s)")

    # Check whether tasks on different workers overlapped
    overlap = any(
        a["worker_pid"] != b["worker_pid"]
        and max(a["task_start"], b["task_start"])
        < min(a["task_end"], b["task_end"])
        for a in results
        for b in results
    )

    print("\nConcurrent task execution:", overlap)

    # Verify independent outputs
    expected = {acq["name"] for acq in selected}
    completed = [r["acquisition"] for r in results]

    assert set(completed) == expected
    assert len(completed) == len(expected)

    for result in results:

        mask_path = out_dir / (
            result["acquisition"] + "_pred.tiff"
        )

        assert mask_path.exists()

        mask = tifffile.imread(mask_path)

        assert mask.shape == (
            result["height"],
            result["width"]
        )

    # Save task distribution evidence
    csv_path = out_dir / "task_distribution.csv"

    with open(csv_path, "w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n===== TEST RESULTS =====")
    print("Acquisitions requested:", args.size)
    print("Acquisitions completed:", len(results))
    print("Processes requested:", args.processes)
    print("Processes used:", len(distribution))
    print("Independent output masks: PASSED")
    print(f"Total execution time: {elapsed:.2f} seconds")
    print("Results saved:", csv_path)

    if len(distribution) < args.processes or not overlap:
        print("WARNING: Concurrent execution was not fully demonstrated.")


if __name__ == "__main__":
    mp.freeze_support()
    main()
