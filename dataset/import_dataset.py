"""Create task folders from the base kernels in the AI CUDA Engineer Archive."""

from pathlib import Path
import re

from datasets import load_dataset
import yaml

ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = ROOT / "tasks"
DATASET_NAME = "SakanaAI/AI-CUDA-Engineer-Archive"

# evaluation settings written to every task.yaml
EVALUATION_DEFAULTS = {
    "seed": 0,
    "rtol": 1e-3,
    "atol": 1e-2,
    "warmup_iters": 10,
    "timed_iters": 50,
}

# per-task changes to the defaults, keyed by (Level_ID, Task_ID)
# e.g. {(1, 6): {"atol": 5e-2}}
EVALUATION_OVERRIDES = {}


def load_archive():
    return load_dataset(DATASET_NAME, cache_dir=ROOT / "dataset")


def select_base_kernels(archive, level):
    """Return the slowest correct kernel of each task in a level, ordered by Task_ID."""
    df = archive[f"level_{level}"].to_pandas()
    usable = df[df["Correct"] & df["CUDA_Runtime"].notna()]
    slowest = usable.groupby("Task_ID")["CUDA_Speedup_Native"].idxmin()
    return usable.loc[slowest].sort_values("Task_ID")


def build_task_config(row, name):
    level_id, task_id = int(row["Level_ID"]), int(row["Task_ID"])
    return {
        "name": name,
        "level_id": level_id,
        "task_id": task_id,
        "files": {
            "kernel": "kernel.cu",
            "reference": "reference.py",
        },
        # dataset measurements from different hardware, for information only
        "source": {
            "kernel_name": str(row["Kernel_Name"]),
            "cuda_runtime": float(row["CUDA_Runtime"]),
            "pytorch_runtime": float(row["PyTorch_Native_Runtime"]),
            "speedup_native": float(row["CUDA_Speedup_Native"]),
        },
        "evaluation": {
            **EVALUATION_DEFAULTS,
            **EVALUATION_OVERRIDES.get((level_id, task_id), {}),
        },
    }


def write_task(row):
    """Write one task folder, overwriting any existing files in it."""
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(row["Op_Name"]))
    task_dir = TASKS_DIR / f"level{int(row['Level_ID'])}" / name
    task_dir.mkdir(parents=True, exist_ok=True)

    config = build_task_config(row, name)
    (task_dir / "kernel.cu").write_text(row["CUDA_Code"])
    (task_dir / "reference.py").write_text(row["PyTorch_Code_Functional"])
    (task_dir / "task.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Wrote {task_dir}")


def generate_first10_level1(archive):
    """Create task folders for the first 10 level 1 base kernels."""
    for _, row in select_base_kernels(archive, level=1).head(10).iterrows():
        write_task(row)


def main():
    generate_first10_level1(load_archive())


if __name__ == "__main__":
    main()
