"""Create task folders from the base kernels in the AI CUDA Engineer Archive."""

from pathlib import Path
import re
import sys

from datasets import load_dataset
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so that harness/ can be imported when run as a script

from harness.library_check import find_library_calls  # noqa: E402

TASKS_DIR = ROOT / "tasks"
# Comparison kernels only. The agent and the RL code must never read this folder.
BASELINES_DIR = ROOT / "baselines" / "sakana"
DATASET_NAME = "SakanaAI/AI-CUDA-Engineer-Archive"

# Correctness tolerances: |kernel - reference| <= atol + rtol * |reference|.
# KernelBench used 1e-2 for both in v0 and uses 1e-4 for float32 now.
VERIFY_DEFAULTS = {"rtol": 1e-3, "atol": 1e-2, "seeds": [0, 1, 2]}
TIMING_DEFAULTS = {"warmup": 10, "iters": 50, "stat": "median"}

# Matrix multiplication tasks, keyed by (Level_ID, Task_ID). Any other task is "other".
GEMM_TASKS = {(1, task_id) for task_id in (1, 2, 3, 6, 7, 8, 9, 10)}


# How many of Sakana's fastest kernels to keep per task. More than one, because
# the recorded speedups are unreliable and the top kernel may fail our checks.
NUM_BASELINES = 5


def load_archive():
    return load_dataset(DATASET_NAME, cache_dir=ROOT / ".cache" / "datasets")


def usable_kernels(archive, level):
    """Return the kernels of a level that are recorded as correct and have a runtime."""
    df = archive[f"level_{level}"].to_pandas()
    return df[df["Correct"] & df["CUDA_Runtime"].notna()]


def select_base_kernels(archive, level):
    """Return the slowest correct kernel of each task in a level, ordered by Task_ID."""
    usable = usable_kernels(archive, level)
    slowest = usable.groupby("Task_ID")["CUDA_Speedup_Native"].idxmin()
    return usable.loc[slowest].sort_values("Task_ID")


def select_best_kernels(archive, level, task_id):
    """Return a task's fastest distinct kernels by recorded speedup, best first.

    The first table holds kernels that do the work in their own CUDA code. The second
    holds any in the overall top NUM_BASELINES that call a library such as cuBLAS.
    """
    usable = usable_kernels(archive, level)
    ranked = usable[usable["Task_ID"] == task_id].sort_values(
        "CUDA_Speedup_Native", ascending=False, kind="stable"
    )
    ranked = ranked.drop_duplicates("CUDA_Code")
    uses_library = ranked["CUDA_Code"].map(lambda code: bool(find_library_calls(code)))
    top = ranked.head(NUM_BASELINES)
    return ranked[~uses_library].head(NUM_BASELINES), top[uses_library.loc[top.index]]


def task_name(row):
    """Return the folder name of a task."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(row["Op_Name"]))


def recorded_numbers(row):
    """Return the dataset's measurements. Other hardware, so for information only."""
    return {
        "cuda_runtime": float(row["CUDA_Runtime"]),
        "torch_native": float(row["PyTorch_Native_Runtime"]),
        "speedup_native": float(row["CUDA_Speedup_Native"]),
    }


def build_task_config(row, name):
    """Return the default contents of task.yaml. Split and extra_shapes are set by hand."""
    key = level_id, task_id = int(row["Level_ID"]), int(row["Task_ID"])
    slug = re.sub(r"^\d+_", "", name).strip("_").lower()
    return {
        "id": f"L{level_id}_T{task_id}_{slug}",
        "family": "gemm" if key in GEMM_TASKS else "other",
        "split": "unassigned",
        "source": {
            "dataset": DATASET_NAME,
            "level": level_id,
            "task_id": task_id,
            "kernel_name": str(row["Kernel_Name"]),
            "license": "cc-by-4.0",
            "recorded": recorded_numbers(row),
        },
        "build": {"type": "torch_extension", "entry": "forward"},
        "inputs": {"dtype": "float32", "extra_shapes": []},
        "verify": VERIFY_DEFAULTS,
        "timing": TIMING_DEFAULTS,
    }


def keep_manual_edits(config, path):
    """Carry over the fields that are edited by hand from an existing task.yaml."""
    if not path.exists():
        return
    old = yaml.safe_load(path.read_text()) or {}
    for field in ("family", "split"):
        if field in old:
            config[field] = old[field]
    if "extra_shapes" in old.get("inputs", {}):
        config["inputs"]["extra_shapes"] = old["inputs"]["extra_shapes"]


def write_task(row):
    """Write one task folder. Manual family, split and extra_shapes edits are kept."""
    name = task_name(row)
    task_dir = TASKS_DIR / f"level{int(row['Level_ID'])}" / name
    task_dir.mkdir(parents=True, exist_ok=True)

    config = build_task_config(row, name)
    keep_manual_edits(config, task_dir / "task.yaml")
    (task_dir / "kernel.cu").write_text(row["CUDA_Code"])
    (task_dir / "reference.py").write_text(row["PyTorch_Code_Functional"])
    # default_flow_style=None puts innermost lists and dicts on one line
    text = yaml.safe_dump(config, sort_keys=False, default_flow_style=None, width=100)
    (task_dir / "task.yaml").write_text(text)
    print(f"Wrote {task_dir}")
    if config["split"] == "unassigned":
        print("  TODO: set split in task.yaml")
    if not config["inputs"]["extra_shapes"]:
        print("  TODO: add extra_shapes in task.yaml")


def write_baselines(archive, row):
    """Write Sakana's fastest kernels for the task that this base kernel belongs to."""
    level_id, task_id = int(row["Level_ID"]), int(row["Task_ID"])
    out_dir = BASELINES_DIR / f"level{level_id}" / task_name(row)
    out_dir.mkdir(parents=True, exist_ok=True)

    for old in out_dir.glob("*rank*.cu"):
        old.unlink()

    kernels = []
    own_code, library = select_best_kernels(archive, level_id, task_id)
    for prefix, table in (("rank", own_code), ("library_rank", library)):
        for rank, (_, kernel) in enumerate(table.iterrows(), start=1):
            file_name = f"{prefix}{rank}.cu"
            (out_dir / file_name).write_text(kernel["CUDA_Code"])
            kernels.append({
                "file": file_name,
                "kernel_name": str(kernel["Kernel_Name"]),
                "library_calls": find_library_calls(kernel["CUDA_Code"]),
                "recorded": recorded_numbers(kernel),
            })
    info = {
        "dataset": DATASET_NAME,
        "license": "cc-by-4.0",
        "level": level_id,
        "task_id": task_id,
        "kernels": kernels,
    }
    text = yaml.safe_dump(info, sort_keys=False, default_flow_style=None, width=100)
    (out_dir / "info.yaml").write_text(text)
    print(f"Wrote {out_dir} ({len(kernels)} kernels)")


def generate_first10_level1(archive):
    """Create task and baseline folders for the first 10 level 1 base kernels."""
    for _, row in select_base_kernels(archive, level=1).head(10).iterrows():
        write_task(row)
        write_baselines(archive, row)


def main():
    generate_first10_level1(load_archive())


if __name__ == "__main__":
    main()
