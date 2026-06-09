import os
import numpy as np
import pandas as pd


# ============================================================
# Config
# ============================================================

TICKER = "AAPL"
PRICE_PATH = f"data/raw/{TICKER}.csv"
OUTPUT_DIR = "outputs/data_quality"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# Helper functions
# ============================================================

def load_price_data(path: str) -> pd.DataFrame:
    """Load price CSV and clean Yahoo/yfinance style files."""
    df = pd.read_csv(path)

    # Sometimes yfinance saves an extra row like:
    # Price,Adj Close,Close,High,Low,Open,Volume
    # Ticker,AAPL,AAPL,AAPL,AAPL,AAPL,AAPL
    # Date,...
    # This removes rows where Close/Open/etc are not numeric.
    if "Price" in df.columns:
        df = df.rename(columns={"Price": "Date"})

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"],format= "mixed", errors="coerce")
        df = df.dropna(subset=["Date"])
        df = df.sort_values("Date")
        df = df.set_index("Date")

    # Convert price columns to numeric
    numeric_cols = ["Adj Close", "Close", "High", "Low", "Open", "Volume"]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove rows where main OHLC data is missing
    needed = [c for c in ["Close", "High", "Low", "Open", "Volume"] if c in df.columns]
    df = df.dropna(subset=needed)

    return df


def iqr_outliers(series: pd.Series, factor: float = 1.5):
    """Detect outliers using IQR method."""
    s = pd.to_numeric(series, errors="coerce").dropna()

    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1

    lower = q1 - factor * iqr
    upper = q3 + factor * iqr

    mask = (series < lower) | (series > upper)

    return mask, lower, upper


def zscore_outliers(series: pd.Series, threshold: float = 4.0):
    """Detect extreme values using z-score."""
    s = pd.to_numeric(series, errors="coerce")
    mean = s.mean()
    std = s.std()

    if std == 0 or pd.isna(std):
        return pd.Series(False, index=series.index)

    z = (s - mean) / std
    return z.abs() > threshold


def check_missing_values(df: pd.DataFrame):
    """Report missing values per column."""
    missing = df.isna().sum()
    missing_pct = df.isna().mean() * 100

    report = pd.DataFrame({
        "missing_count": missing,
        "missing_pct": missing_pct.round(2),
    }).sort_values("missing_pct", ascending=False)

    return report


def check_duplicate_dates(df: pd.DataFrame):
    """Check duplicate dates in index."""
    if not isinstance(df.index, pd.DatetimeIndex):
        return pd.DataFrame()

    duplicates = df[df.index.duplicated(keep=False)]
    return duplicates


def check_price_outliers(df: pd.DataFrame):
    """Check suspicious daily returns."""
    out = df.copy()

    if "Close" not in out.columns:
        raise ValueError("Close column not found.")

    out["RET_1D"] = out["Close"].pct_change()

    # Big return thresholds for stock data
    out["BIG_MOVE_5PCT"] = out["RET_1D"].abs() > 0.05
    out["BIG_MOVE_10PCT"] = out["RET_1D"].abs() > 0.10

    iqr_mask, lower, upper = iqr_outliers(out["RET_1D"], factor=3.0)
    z_mask = zscore_outliers(out["RET_1D"], threshold=4.0)

    out["IQR_OUTLIER"] = iqr_mask
    out["ZSCORE_OUTLIER"] = z_mask

    suspicious = out[
        out["BIG_MOVE_5PCT"]
        | out["BIG_MOVE_10PCT"]
        | out["IQR_OUTLIER"]
        | out["ZSCORE_OUTLIER"]
    ].copy()

    summary = {
        "n_rows": len(out),
        "return_mean": out["RET_1D"].mean(),
        "return_std": out["RET_1D"].std(),
        "return_min": out["RET_1D"].min(),
        "return_max": out["RET_1D"].max(),
        "big_moves_5pct": int(out["BIG_MOVE_5PCT"].sum()),
        "big_moves_10pct": int(out["BIG_MOVE_10PCT"].sum()),
        "iqr_outliers": int(out["IQR_OUTLIER"].sum()),
        "zscore_outliers": int(out["ZSCORE_OUTLIER"].sum()),
        "iqr_lower": lower,
        "iqr_upper": upper,
    }

    return out, suspicious, summary


def check_numeric_feature_outliers(df: pd.DataFrame):
    """Check outliers in all numeric columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    rows = []

    for col in numeric_cols:
        s = df[col]

        iqr_mask, lower, upper = iqr_outliers(s, factor=3.0)
        z_mask = zscore_outliers(s, threshold=4.0)

        rows.append({
            "column": col,
            "missing": int(s.isna().sum()),
            "mean": s.mean(),
            "std": s.std(),
            "min": s.min(),
            "max": s.max(),
            "iqr_outliers": int(iqr_mask.sum()),
            "zscore_outliers": int(z_mask.sum()),
            "iqr_lower": lower,
            "iqr_upper": upper,
        })

    report = pd.DataFrame(rows)
    report = report.sort_values(["zscore_outliers", "iqr_outliers"], ascending=False)

    return report


def check_noise_target(df: pd.DataFrame, horizons=(1, 3, 5), thresholds=(0.001, 0.003, 0.005)):
    """
    Check how noisy the target is.
    Small future returns are noisy because direction can easily flip.
    """
    rows = []

    for h in horizons:
        future_ret = df["Close"].shift(-h) / df["Close"] - 1.0

        for thr in thresholds:
            valid = future_ret.dropna()
            noisy = valid.abs() < thr
            up = valid > 0

            rows.append({
                "horizon_days": h,
                "noise_threshold": thr,
                "total_rows": int(len(valid)),
                "noisy_rows": int(noisy.sum()),
                "noisy_pct": round(noisy.mean() * 100, 2),
                "up_pct": round(up.mean() * 100, 2),
                "down_pct": round((~up).mean() * 100, 2),
            })

    return pd.DataFrame(rows)


# ============================================================
# Main
# ============================================================

def main():
    print(f"\nLoading data: {PRICE_PATH}")
    df = load_price_data(PRICE_PATH)

    print("\nBasic shape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    # Missing values
    missing_report = check_missing_values(df)
    missing_path = os.path.join(OUTPUT_DIR, f"{TICKER}_missing_values.csv")
    missing_report.to_csv(missing_path)

    print("\nMissing values:")
    print(missing_report.head(20))

    # Duplicate dates
    duplicates = check_duplicate_dates(df)
    duplicate_path = os.path.join(OUTPUT_DIR, f"{TICKER}_duplicate_dates.csv")
    duplicates.to_csv(duplicate_path)

    print(f"\nDuplicate dates: {len(duplicates)}")

    # Price outliers
    full_price_check, suspicious, price_summary = check_price_outliers(df)

    suspicious_path = os.path.join(OUTPUT_DIR, f"{TICKER}_suspicious_price_moves.csv")
    suspicious.to_csv(suspicious_path)

    print("\nPrice outlier summary:")
    for k, v in price_summary.items():
        print(f"{k}: {v}")

    print("\nTop suspicious price moves:")
    cols_to_show = ["Open", "High", "Low", "Close", "Volume", "RET_1D"]
    existing_cols = [c for c in cols_to_show if c in suspicious.columns]
    print(suspicious[existing_cols].sort_values("RET_1D", key=lambda x: x.abs(), ascending=False).head(20))

    # Numeric feature outliers
    feature_report = check_numeric_feature_outliers(df)
    feature_report_path = os.path.join(OUTPUT_DIR, f"{TICKER}_numeric_outliers.csv")
    feature_report.to_csv(feature_report_path, index=False)

    print("\nNumeric feature outlier report:")
    print(feature_report.head(20))

    # Target noise
    noise_report = check_noise_target(df)
    noise_path = os.path.join(OUTPUT_DIR, f"{TICKER}_target_noise.csv")
    noise_report.to_csv(noise_path, index=False)

    print("\nTarget noise report:")
    print(noise_report)

    print("\nSaved reports:")
    print(missing_path)
    print(duplicate_path)
    print(suspicious_path)
    print(feature_report_path)
    print(noise_path)


if __name__ == "__main__":
    main()