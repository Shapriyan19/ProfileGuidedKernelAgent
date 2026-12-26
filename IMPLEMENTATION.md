# Implementation

## Preparation

### 1. Environment setup
- Python >= 3.12, managed with `uv` (`pyproject.toml`, `uv.lock`).
- Dependencies: `datasets`, `pandas`, `pyyaml`, `torch` (CUDA 13.0 build), and `pytest` for development. (Standard library modules such as `re` must not be listed.)
- Install with `uv sync`.

### 2. Import the dataset
Script: `dataset/import_dataset.py`

1. Load `SakanaAI/AI-CUDA-Engineer-Archive` with `datasets.load_dataset`, caching under `.cache/datasets/` (ignored by git).
2. Convert a level (`level_1`, `level_2` or `level_3`) to a dataframe when it is needed.

### 3. Select the base kernels
`select_base_kernels(archive, level)` keeps only usable kernels, then picks one per task:

1. Filter rows where `Correct` is true and `CUDA_Runtime` is not null.
2. Group by `Task_ID`.
3. Keep the row with the lowest `CUDA_Speedup_Native` (`idxmin`). This is the slowest correct kernel, used as the starting point to optimise.

Resulting counts: level 1 = 91, level 2 = 98, level 3 = 40 tasks.

Known caveats:
- Some tasks have no correct kernel, so counts are below the 100 / 100 / 50 KernelBench tasks.
- A few selected kernels lack `NCU_Profile`, `Torch_Profile` or `Clang_Tidy` (1 in level 1, about 6 in level 3). Filter on `NCU_Profile.notna()` before selection if profiles are required.

### 4. Create task folders
`generate_first10_level1(archive)` takes the first 10 level 1 base kernels, ordered by `Task_ID`, and calls `write_task(row)` for each. Levels 2 and 3 are not generated yet.

Each task gets a folder `tasks/level<Level_ID>/<Op_Name>/`. `Op_Name` already starts with the task number (for example `1_Square_matrix_multiplication_`), and unsafe characters are replaced with `_`.

| File | Contents |
|---|---|
| `kernel.cu` | Base CUDA kernel to optimise (`CUDA_Code`) |
| `reference.py` | PyTorch reference and its inputs (`PyTorch_Code_Functional`) |
| `task.yaml` | Task metadata and evaluation settings |

Rerunning the script overwrites these files, except for `family`, `split` and `extra_shapes` in `task.yaml`, so keep optimised kernels elsewhere (for example `results/`).

Paths are resolved from the script location (`ROOT = Path(__file__).resolve().parent.parent`), so the script works from any working directory.

### 5. Task configuration
`build_task_config(row, name)` produces the contents of `task.yaml`:

- `id`, `family`, `split`: identify the task and the set it belongs to.
- `source`: dataset row the kernel came from. The `recorded` numbers were measured on different hardware, so they are for information only and must not be used as the baseline.
- `build`: how to compile the kernel and the Python entry point.
- `inputs`: data type, and `extra_shapes` to verify besides the default size. Each key is a size variable in `reference.py`; set it on the module, then call `get_inputs()`.
- `verify`, `timing`: evaluation settings, the same for all tasks.

| Setting | Value | Purpose |
|---|---|---|
| `verify.rtol` | 1e-3 | Allowed error relative to the reference value |
| `verify.atol` | 1e-2 | Fixed allowed error |
| `verify.seeds` | 0, 1, 2 | Fresh random inputs for each seed |
| `timing.warmup` | 10 | Untimed runs before measuring |
| `timing.iters` | 50 | Measured runs, summarised by the median |

A kernel is correct if every element satisfies `|kernel - reference| <= atol + rtol * |reference|`. For comparison, KernelBench used 1e-2 for both tolerances in v0 and now uses 1e-4 for float32. Speedup is `reference time / kernel time`.

Edit `family`, `split` and `extra_shapes` directly in `task.yaml`; a rerun keeps them. `task.yaml` is their only copy, so keep it in git. A new task starts with `split: unassigned` and no extra shapes, and the script prints a reminder to fill them in. Its family is `other` unless it is listed in `GEMM_TASKS`. Change the other settings through `VERIFY_DEFAULTS` and `TIMING_DEFAULTS` in the script, then rerun it.

### 6. Sakana baselines
`write_baselines(archive, row)` saves the 5 fastest distinct kernels of each task that use their own CUDA code, by recorded speedup, to `baselines/sakana/level<N>/<task>/rank<1-5>.cu`, with their names and recorded numbers in `info.yaml`.

- They are for comparison only. The agent and the RL code must never read them, or the results would be contaminated.
- Kernels in the overall top 5 that call a library (cuBLAS, in tasks 2, 7 and 8) are saved as `library_rank<n>.cu`. They are kept as a record and are not a baseline, because PyTorch already shows cuBLAS speed.
- `harness/library_check.py` decides which is which. It allows a short list of PyTorch functions, such as `torch::zeros`, and flags the rest. It is a text check, so large speedups still need a manual review.
- The recorded ranking is not trusted. Each `rank<1-5>.cu` must be verified and timed by the harness, and the fastest one that passes becomes the "Sakana best" baseline.

### 7. Run
```
uv run python dataset/import_dataset.py
```