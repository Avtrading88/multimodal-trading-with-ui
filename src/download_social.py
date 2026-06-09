import os
import pandas as pd
from datasets import load_dataset

os.makedirs("data/social", exist_ok= True)

def save_hf(dataset_name: str, split: str = "train", output_path: str = "data/social/out.parquet"):
    ds = load_dataset(dataset_name, split=split)
    df = ds.to_pandas()
    df.to_parquet(output_path, index=False)
    print("Saved", output_path, df.shape, "from", dataset_name)

if __name__ == "__main__":
    # Creates the file your pipeline is missing:
    save_hf(
        "StephanAkkerman/stock-market-tweets-data",
        split="train",
        output_path="data/social/hf_stock_market_tweets.parquet"
    )

    # Optional extra dataset (only if you actually use it elsewhere)
    save_hf(
        "StephanAkkerman/financial-tweets-stocks",
        split="train",
        output_path="data/social/hf_financial_tweets_stocks.parquet"
    )
