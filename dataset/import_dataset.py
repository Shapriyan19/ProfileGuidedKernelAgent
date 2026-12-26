from datasets import load_dataset
from pathlib import Path
import os
import re
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

dataset = load_dataset(
    "SakanaAI/AI-CUDA-Engineer-Archive",
    cache_dir=ROOT / "dataset"
)

# creating dataframes based on different levels
df_level1 = pd.DataFrame(dataset["level_1"])
df_level2 = pd.DataFrame(dataset["level_2"])
df_level3 = pd.DataFrame(dataset["level_3"])

# creating dataframe for base kernels from different levels
df_base_kernels_level1 = df_level1[df_level1["Correct"] & df_level1["CUDA_Runtime"].notna()]
df_base_kernels_level1 = df_base_kernels_level1.loc[
    df_base_kernels_level1.groupby(["Level_ID", "Task_ID"])["CUDA_Speedup_Native"].idxmin()
]

df_base_kernels_level2 = df_level2[df_level2["Correct"] & df_level2["CUDA_Runtime"].notna()]
df_base_kernels_level2 = df_base_kernels_level2.loc[
    df_base_kernels_level2.groupby(["Level_ID", "Task_ID"])["CUDA_Speedup_Native"].idxmin()
]

df_base_kernels_level3 = df_level3[df_level3["Correct"] & df_level3["CUDA_Runtime"].notna()]
df_base_kernels_level3 = df_base_kernels_level3.loc[
    df_base_kernels_level3.groupby(["Level_ID", "Task_ID"])["CUDA_Speedup_Native"].idxmin()
]

TASKS_DIR = ROOT / "tasks"

# first 10 level 1 base kernels, ordered by Task_ID
first_10 = df_base_kernels_level1.sort_values("Task_ID").head(10)

for _, row in first_10.iterrows():
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(row["Op_Name"]))
    task_dir = TASKS_DIR / safe_name
    os.makedirs(task_dir, exist_ok=True)
    (task_dir / "kernel.cu").write_text(row["CUDA_Code"])
    (task_dir/ "reference.py").write_text(row["PyTorch_Code_Functional"])
    print(f"Wrote {task_dir / 'kernel.cu'}")
    print(f"Wrote {task_dir/ 'reference.py'}")

# print(df_base_kernels_level1.count())
# print(df_base_kernels_level2.count())
# print(df_base_kernels_level3.count())
# df_base_kernels = df_level1.loc[(df_level1["Correct"]==True)]

# df_l1 = dataset["level_1"].to_pandas()
# print(df_l1.columns)