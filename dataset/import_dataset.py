from datasets import load_dataset


dataset = load_dataset(
    "SakanaAI/AI-CUDA-Engineer-Archive",
    cache_dir="./dataset"
)

df_l1 = dataset["level_1"].to_pandas()
print(df_l1.columns)