import torch
import os
import json
import pandas as pd
import time

import mlflow
import mlflow.sklearn

from finbert_sentiment import load_and_score_news
from experiment_tracking import setup_mlflow, log_metrics_safe, log_artifact_if_exists
from monitor_evidently import save_evidently_report

from indicators import add_indicators
from data_utils import load_price_csv, merge_sentiment
from model import walk_forward_classify, fit_final_model

from signals import make_signals_realistic, perf_realistic
from tweets_features import build_daily_tweet_features
from social_features import build_social_daily
from download_data import download_hf_stock_tweets_data

from timesfm_features import build_timesfm_features

from tqdm import tqdm

# Optional FinBERT sentiment:
# Put news files here:
#   data/news/VOW3.DE.csv
#   data/news/ZIM.csv
# Format must be: columns: date,text
USE_FINBERT = True

# Load HF twitter dataset
TWEET_CACHE = "data/raw/stock_tweets_filtered.csv"
FORCE_REFRESH_TWEETS = False  # set True if you want to rebuild cache

if (not FORCE_REFRESH_TWEETS) and os.path.exists(TWEET_CACHE):
    print(f"Loading cached tweets: {TWEET_CACHE}")
    TWEETS_DF = pd.read_csv(TWEET_CACHE)
else:
    TWEETS_DF = download_hf_stock_tweets_data()
    # The function seems to save this file already,
    # but writing again doesn't hurt and guarantees it exists.
    try:
        os.makedirs(os.path.dirname(TWEET_CACHE), exist_ok= True)
        TWEETS_DF.to_csv(TWEET_CACHE, index= False)
        print(f"Saved tweet cache: {TWEET_CACHE}")
    except Exception as e:
        print(f"[WARN] Could not save tweet cache: {e}")

print("Total tweets:", len(TWEETS_DF))
print("AAPL mentions:", TWEETS_DF["text"].astype(str).str.contains(r"\$aapl", case= False, na= False).sum())

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))



COMPANY = {
    "AAPL": "Apple",
    "NVDA": "NVIDIA",
    "MSFT": "Microsoft",
    "BTC-USD": "Bitcoin",
    "ETH-USD": "Ethereum",
}

def _try_load_parquet(path: str):
    if os.path.exists(path):
        return pd.read_parquet(path)
    print(f"[WARN] Missing parquet: {path} (skipping)")
    return None

def _try_load_csv(path: str):
    if os.path.exists(path):
        return pd.read_csv(path)
    print(f"[WARN] Missing csv: {path} (skipping)")
    return None

HF1 = _try_load_parquet("data/social/hf_stock_market_tweets.parquet")
HF2 = _try_load_parquet("data/social/hf_financial_tweets_stocks.parquet")
ST  = _try_load_csv("data/social/stocktwits_raw.csv")

SOCIAL_SOURCES = [x for x in (HF1, HF2, ST) if x is not None]

if not SOCIAL_SOURCES:
    print("[WARN] No social source files found in data/social/. Social features will be disabled.")


def try_load_finbert(ticker: str):
    """Loads FinBERT daily sentiment if data/news/<ticker>.csv exists."""
    if not USE_FINBERT:
        return None

    news_path = f"data/news/{ticker}.csv"
    if not os.path.exists(news_path):
        return None

    return load_and_score_news(news_path)

# MLflow setup
def run_one(ticker: str):
    setup_mlflow(tracking_uri="sqlite:///mlflow.db", experiment_name="multimodal-trading")

    t0 = time.perf_counter()
    print(f"\n Running pipeline for {ticker}")

    with mlflow.start_run(run_name=f"{ticker}_pipeline"):
        mlflow.log_param("ticker", ticker)
        mlflow.log_param("use_finbert", USE_FINBERT)
        mlflow.log_param("horizon", 3)

        # Load price CSV
        path = f"data/raw/{ticker.replace('.', '_')}.csv"
        if not os.path.exists(path):
            print(f"[INFO] Missing price CSV for {ticker}. Attempting download...")
            try:
                # If your download_data.py exposes a function for one ticker, call it here.
                # Example (adjust to your actual function names):
                # from download_data import download_prices_for_tickers
                # download_prices_for_tickers([ticker])

                # Fallback message if not implemented:
                raise FileNotFoundError(
                    f"Missing price CSV for {ticker}. Expected: {path}. "
                    f"Please run your download script for this ticker first."
                )
            except Exception as e:
                raise FileNotFoundError(str(e))

        df = load_price_csv(path)
        print(f" Load_price_csv: {time.perf_counter() - t0:.2f}s")
        t0 = time.perf_counter()

        # Add indicators/features
        df = add_indicators(df)
        print(f" add_indicators: {time.perf_counter() - t0:.2f}s")

        # TimesFM 2.5 forecast features
        t0 = time.perf_counter()

        timesfm_daily = build_timesfm_features(
            df=df,
            ticker=ticker,
            prediction_length=5,
            min_context=750,
            context_len=1024,
            step=20,
        )

        if timesfm_daily is not None and len(timesfm_daily.columns) > 0:
            df = df.join(timesfm_daily, how="left")
            for c in timesfm_daily.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

        print(f" TimesFM-2.5 features: {time.perf_counter() - t0:.2f}s")
        t0 = time.perf_counter()

        company_name = COMPANY.get(ticker, ticker)

        if SOCIAL_SOURCES:
            social_daily = build_social_daily(
                sources= SOCIAL_SOURCES,
                ticker= ticker,
                company= company_name,
                min_engagement= 0,
                elite_threshold= 5,
                baseline_subtract_market= True
            )

            df = df.join(social_daily, how= "left")
            df["SOCIAL_MISSING"] = df[social_daily.columns[0]].isna().astype(int)

            for c in social_daily.columns:
                df[c] = pd.to_numeric(df[c], errors= "coerce").fillna(0.0)
        else:
            df["SOCIAL_MISSING"] = 1

        # Twitter features (HF dataset)
        tweet_daily = build_daily_tweet_features(
            tweets_df= TWEETS_DF,
            ticker= ticker,
            company_name= company_name,
            min_likes= 0,
            elite_likes= 10,
            use_finbert= USE_FINBERT,
            use_twitter_roberta= False,
            baseline_subtract_market= True
        )
        print(f"\n Tweet features: {time.perf_counter() - t0:.2f}s")
        t0 = time.perf_counter()
        df = df.join(tweet_daily, how= "left")

        # Fill missing tweet days safely
        df["TWEET_MISSING"] = df["T_SENT_REL"].isna().astype(int)
        for col in tweet_daily.columns:
            df[col] = pd.to_numeric(df[col], errors= "coerce").fillna(0.0)

        # Merge sentiment if available
        sentiment = try_load_finbert(ticker)
        if sentiment is not None:
            df = merge_sentiment(df, sentiment)
        else:
            df["FINBERT_SENT"] = 0.0  # fallback feature

        # Walk-forward classification (predict P(up))
        out, cls_metrics = walk_forward_classify(df, horizon= 3)
        print(f"\n Tweet features: {time.perf_counter() - t0:.2f}s")
        t0 = time.perf_counter()

        # Realistic trading logic:
        sig = make_signals_realistic(out, disable_trend_for= {"ZIM"}, ticker= ticker)
        print(f"Signals + Backtest: {time.perf_counter() - t0:.2f}s")

        # Save equity curve + diagnostics
        os.makedirs("outputs", exist_ok= True)
        out_csv = f"outputs/equity_{ticker.replace('.','_')}.csv"
        sig.to_csv(out_csv)

        # Compute realistic performance stats
        metrics = perf_realistic(sig)
        metrics.update(cls_metrics)
        metrics["equity_csv"] = out_csv

        # MLflow logging
        log_metrics_safe(metrics, prefix= "backtest_")
        log_metrics_safe(cls_metrics, prefix= "cls_")
        log_artifact_if_exists(out_csv, artifact_path= "equity_curves")

        # Train + log a final model on the full dataset
        final_model, feat_cols, train_metrics = fit_final_model(df, horizon= 3)
        log_metrics_safe(train_metrics, prefix= "train_")
        mlflow.log_param("n_features", len(feat_cols))
        mlflow.sklearn.log_model(final_model, artifact_path= "model", registered_model_name= None)

        # If model produced probabilities but not hard labels:
        if "P_UP" not in out.columns and "P_UP_PROBA" in out.columns:
            out["P_UP"] = (out["P_UP_PROBA"] >= 0.5).astype(int)

        # Evidently monitoring report
        # Evidently monitoring report
        try:
            if "Y_UP" not in out.columns:
                raise ValueError("Evidently needs column 'Y_UP' in `out` (true label).")
            if "P_UP" not in out.columns:
                raise ValueError("Evidently needs column 'P_UP' in `out` (predicted label).")

            split_idx = int(len(out) * 0.7)
            df_ref = out.iloc[:split_idx].copy()
            df_cur = out.iloc[split_idx:].copy()

            rep_path = save_evidently_report(df_ref, df_cur, ticker= ticker)

            log_artifact_if_exists(rep_path, artifact_path= "evidently")
            metrics["evidently_report"] = rep_path

        except Exception as e:
            mlflow.log_param("evidently_error", str(e))

        return metrics

# Formatter Functions
# JSON/output to show strings like "51.80%"
def format_percent(x, digits= 2):
    if x is None:
        return None
    return f"{x*100:.{digits}f}%"

def format_num(x, digits= 2):
    if x is None:
        return None
    return f"{x:.{digits}f}"

def format_results_percent_strings(results: dict) -> dict:
    out = {}
    for ticker, m in results.items():
        mm = dict(m)

        # Rate fields -> percent strings
        for k, d in [
            ("cagr", 4),
            ("ann_vol", 4),
            ("max_drawdown", 2),
            ("avg_trade_ret", 3),
            ("accuracy", 2),
        ]:
            if k in mm:
                mm[k] = format_percent(mm[k], digits= d)

        # Keep Sharpe as a plain number string (not percent)
        if "sharpe" in mm:
            mm["sharpe"] = format_num(mm["sharpe"], digits= 2)

        # Turnover is unitless (x/year)
        if "turnover" in mm:
            mm["turnover"] = f'{mm["turnover"]:.2f}x/year'

        out[ticker] = mm
    return out

def run_pipeline_for_ticker(ticker: str, return_series: bool = True) -> dict:

    """
    API-friendly wrapper for your pipeline.

    - Runs your existing run_one(ticker)
    - Returns JSON-safe output for the web UI
    - Optionally reads the saved equity CSV and prepares chart data
    """
    ticker = ticker.strip().upper()

    # Run your existing logic (MLflow, signals, backtest, etc.)
    metrics = run_one(ticker)

    response = {
        "ticker": ticker,
        "metrics": metrics,
    }

    if not return_series:
        return response

    # run_one(...) saves a CSV like outputs/equity_AAPL.csv or outputs/equity_BTC-USD.csv
    equity_csv = metrics.get("equity_csv")
    empty_series = {"dates": [], "close": [], "equity": [], "signal": []}

    if not equity_csv or not os.path.exists(equity_csv):
        response["series"] = empty_series
        response["series_error"] = "No equity CSV found after pipeline run."
        return response

    try:
        sig = pd.read_csv(equity_csv)

        # Find a date column (different projects use different names)
        date_col = None
        for c in ["Date", "date", "Datetime", "datetime", "index"]:
            if c in sig.columns:
                date_col = c
                break

        if date_col is not None:
            dates = pd.to_datetime(sig[date_col], errors="coerce").astype(str).tolist()
        else:
            # fallback if no date column exists
            dates = [str(i) for i in range(len(sig))]

        def pick_col(df, candidates):
            for c in candidates:
                if c in df.columns:
                    return pd.to_numeric(df[c], errors="coerce").tolist()
            return [None] * len(df)

        # Try common column names used in backtest outputs
        close = pick_col(sig, ["Close", "close", "Adj Close", "adj_close"])
        equity = pick_col(sig, ["equity", "Equity", "portfolio_value", "Portfolio", "TOTAL_EQUITY"])
        signal = pick_col(sig, ["signal", "Signal", "POSITION", "position", "pos"])

        response["series"] = {
            "dates": dates,
            "close": close,
            "equity": equity,
            "signal": signal,
        }

        # Helpful for debugging if chart is empty
        response["series_columns"] = list(sig.columns)

    except Exception as e:
        response["series"] = empty_series
        response["series_error"] = f"Could not parse equity CSV: {e}"

    return response

def main():
    start_total = time.perf_counter()

    os.makedirs("data/processed", exist_ok= True)
    os.makedirs("outputs", exist_ok= True)

    results = {}

    tickers = ["AAPL"]  # change manually for script runs, e.g. ["NVDA"] or ["BTC-USD"]

    for t in tqdm(tickers, desc="Processing tickers"):
        t_start = time.perf_counter()
        api_result = run_pipeline_for_ticker(t, return_series=False)  # reuse wrapper
        results[t] = api_result["metrics"]
        print(f"\n {t} finished in {time.perf_counter() - t_start:.2f}s")

    results_fmt = format_results_percent_strings(results)

    with open("outputs/performance.json", "w", encoding= "utf-8") as f:
        json.dump(results, f, indent= 2)

    with open("outputs/performance_formatted.json", "w", encoding= "utf-8") as f:
        json.dump(results_fmt, f, indent= 2)

    print(json.dumps(results_fmt, indent= 2))

    total_time = time.perf_counter() - start_total
    print(f"\n TOTAL RUNTIME: {total_time:.2f} seconds ({total_time/60:.2f} min)")

if __name__ == "__main__":
    main()