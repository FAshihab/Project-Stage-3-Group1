# ARTI 503 — Stage 3

## Files
- `main.py`: integrated project code, based on the supplied main.py. Existing race, counter, lock, reduction, synchronization and reduction scalability modes are retained.
- `sequential_benchmark.py`: original Stage 1 Python code extracted verbatim from the notebook's writefile cell (excluding the notebook magic).
- `sequential_benchmark.ipynb`: original notebook, unchanged.
- `test_part2.py`: runs the parallel U-Net pipeline on 2 and 5 acquisitions and records worker IDs and task start/end times.
- `results_part2/`: prediction masks and task_distribution.csv from those runs (Section 1.2 of the report).


## Parallel implementation 
The sequential implementation processes one satellite acquisition at a time using the existing `process_acquisition()` pipeline. The parallel implementation applies task-level parallelism with Python multiprocessing. Each acquisition is an independent task consisting of loading, preprocessing, U-Net inference, postprocessing, and saving. No image tiling is introduced. Each worker initializes its own CPU U-Net model once through `init_worker()`, with the same random seed (0) or supplied weights as the sequential model, and uses one PyTorch CPU thread. The `spawn` start method and the `if __name__ == "__main__"` guard support safe process creation on Windows and other platforms. The parent sends acquisition file paths and output settings rather than large image arrays. The `parallel_worker()` function invokes the same `process_acquisition()` routine used by the sequential version.

The task list is submitted to a process pool with `pool.map(..., chunksize=1)`. Individual tasks are dispatched as workers become available, helping balance acquisitions with unequal image sizes. The blocking map call synchronizes task completion and preserves input order. Workers write separate prediction files and return local timing and metric dictionaries; the parent aggregates the results, so no shared mutable counter or lock is required for this pipeline. Pool initialization and warm-up occur outside timed runs. The expected performance improvement is reduced wall-clock processing time when independent acquisitions execute simultaneously on available CPU cores. Actual speedup is limited by scheduling overhead, CPU availability, memory pressure, I/O, and load imbalance.

## What changed
- Existing multiprocessing functions were retained, documented and connected to the acquisition benchmark. `run_parallel()` now explicitly uses `chunksize=1`.
- Removed the channels-last optimization from the supplied main.py and restored the original Stage 1 memory layout. The Stage 1 notebook's default pixel size is 10 m, not 20 m; main.py now uses 10 m too. If the team actually used different settings, use matching settings and rerun both modes.
- Added workload sizes, process counts and repeat counts as CLI options; defaults are 5 and 10 acquisitions, 1/2/4/8 processes, three repetitions (Stage 1 report plan, rather than the notebook's generic 5/10/15/20 and five repeats).
- Added per-workload sequential baselines, per-acquisition records, exact mask comparisons, mask-to-mask IoU and Dice, and summary CSVs. Correctness checks are outside the timed runs.
- Kept other experiment modes unchanged. The existing `all` mode still covers the synchronization/reduction experiments; use `--mode unet` specifically for the full image pipeline.

## Run on your machine
Use a Python environment with CPU PyTorch, NumPy, tifffile and psutil. Clone the same model repository used in Stage 1 and use the same dataset files. The supplied notebook contains the dataset setup commands.

```bash
pip install torch numpy tifffile psutil
git clone https://github.com/lccol/burned-area-baseline.git
python main.py --mode unet --data-dir "PATH_TO_ACQUISITIONS" --repo-dir "burned-area-baseline" --sizes 5,10 --processes 1,2 --repeats 3 --out-dir results_syage3
```

`PATH_TO_ACQUISITIONS` must contain the individual acquisition directories, each with its matching mask and Sentinel-2 TIFF(s). If the data folder contains exactly the ten correct acquisitions in Stage 1 order, the default sorted discovery can be used. Otherwise supply `--selection` followed by the ten exact folder names in the agreed order (the first five constitute the smaller workload). Verify the printed order against the Stage 1 run's per-acquisition CSV, not only the report's display names. Without the original CSV or dataset, the actual order cannot be verified here.

Start with one/two processes; full-resolution U-Net inference may consume substantial RAM per worker. Use `--processes 1,2,4,8` only on suitable machines. Configurations above the workload size or available logical CPUs are skipped. The CPU limit check does not account for every container quota or available RAM. Colab's single physical core is not suitable for a meaningful multi-core scalability assessment. Record at least two CPU architectures as required by the handout.

## Output and interpretation
- `unet_system_info.json`: machine details, settings and acquisition order.
- `unet_benchmark_results.csv`: wall-clock execution times and aggregate stage durations.
- `unet_per_acquisition.csv`: timings, original dimensions and metrics for each task.
- `unet_correctness.csv`: exact mask match and mask-to-mask IoU/Dice versus first sequential run for each workload.
- `unet_performance_summary.csv`: mean time, standard deviation, speedup and efficiency. Speedup = mean sequential time / mean parallel time (same workload and machine); efficiency = speedup / process count × 100.
- TIFF masks are stored separately for each run, mode and input size.

Parallel stage durations are sums of worker times, not wall-clock shares; they may exceed the overall elapsed time. Do not use the reduction microbenchmark as the U-Net pipeline benchmark. IoU/Dice against ground truth are not meaningful detection-accuracy measures with random weights; mask-to-mask agreement checks implementation consistency only. Stage 1 historical values may be reported, but new paired measurements are preferable for fair speedup comparison. Keep raw `runs_*.csv`, `per_acquisition_*.csv` and `system_info_*.json` for final reporting. 