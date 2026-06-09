import yfinance as yf
import os
import pandas as pd
from datasets import load_dataset

TICKERS = ["AAPL", "NVDA"]
START = "2016-01-01"

os.makedirs("data/raw", exist_ok= True)

for t in TICKERS:
    df = yf.download(t, start= START, auto_adjust= False)
    out = f"data/raw/{t.replace('.','_')}.csv"
    df.to_csv(out)
    print("Saved", out, df.shape)

def download_hf_stock_tweets_data() -> pd.DataFrame:
    os.makedirs("data/raw", exist_ok= True)

    ds = load_dataset("StephanAkkerman/stock-market-tweets-data", split= "train")
    df = ds.to_pandas()

    # Cashtags + company name variants
    pattern = r"(?:\$aapl|\baapl\b|\bapple\b)"

    COL = "norm" if "norm" in df.columns else "text"
    df_filt = df[df[COL].astype(str).str.contains(pattern, case= False, na= False, regex= True)].copy()

    # PUT THE QUICK CHECK PRINTS RIGHT HERE
    print("Rows after filter:", len(df_filt))

    if "norm" in df_filt.columns:
        print("AAPL cashtag count (norm):",
              df_filt["norm"].astype(str).str.contains(r"\$aapl", case= False, na= False).sum())

    if "text" in df_filt.columns:
        print("AAPL cashtag count (text):",
              df_filt["text"].astype(str).str.contains(r"\$aapl", case= False, na= False).sum())
    # END CHECK

    # Save the filtered file
    out_path = "data/raw/stock_tweets_filtered.csv"
    df_filt.to_csv(out_path, index= False)
    print("Saved filtered tweets:", out_path, df_filt.shape)

    return df_filt
