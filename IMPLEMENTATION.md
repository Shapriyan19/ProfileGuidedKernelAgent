# Implementation

## Preparation

### 1. Environment setup
- Python >= 3.12, managed with `uv` (`pyproject.toml`, `uv.lock`).
- Dependencies: `datasets`, `pandas`, `pyyaml`. (Standard library modules such as `re` must not be listed.)
- Install with `uv sync`.

### 2. Import the dataset
Script: `dataset/import_dataset.py`

1. Load `SakanaAI/AI-CUDA-Engineer-Archive` with `datasets.load_dataset`, caching under `dataset/`.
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

Rerunning the script overwrites these files, so keep optimised kernels elsewhere (for example `results/`).

Paths are resolved from the script location (`ROOT = Path(__file__).resolve().parent.parent`), so the script works from any working directory.

### 5. Task configuration
`build_task_config(row, name)` produces the contents of `task.yaml`:

- `name`, `level_id`, `task_id`: identify the task.
- `files`: the kernel and reference file names.
- `source`: kernel name, runtimes and speedup from the dataset. They were measured on different hardware, so they are for information only and must not be used as the baseline.
- `evaluation`: settings for comparing the kernel with the reference.

All tasks currently use the same evaluation settings:

| Setting | Value | Purpose |
|---|---|---|
| `seed` | 0 | Same random inputs on every run |
| `rtol` | 1e-3 | Allowed error relative to the reference value |
| `atol` | 1e-2 | Fixed allowed error |
| `warmup_iters` | 10 | Untimed runs before measuring |
| `timed_iters` | 50 | Measured runs, summarised by the median |

A kernel is correct if every element satisfies `|kernel - reference| <= atol + rtol * |reference|`. Speedup is `reference time / kernel time`.

Change the settings in `EVALUATION_DEFAULTS`, or for a single task in `EVALUATION_OVERRIDES`, then rerun the script. Do not edit `task.yaml` directly.

Input shapes are not repeated in `task.yaml`; they come from `get_inputs()` in `reference.py`.

### 6. Run
```
uv run python dataset/import_dataset.py
```