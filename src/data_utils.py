import re
import pandas as pd
import numpy as np

def _smart_to_float(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    s = s.str.replace("\u00a0", "", regex= False).str.replace(" ", "", regex= False)

    def parse_one(x: str):
        if x in ("", "nan", "None"):
            return np.nan

        # If it contains BOTH '.' and ',' decide which one is decimal:
        # German: 1.234,56  -> decimal is comma
        # US:     1,234.56  -> decimal is dot
        if "." in x and "," in x:
            if x.rfind(",") > x.rfind("."):
                # German format
                x = x.replace(".", "")
                x = x.replace(",", ".")
            else:
                # US format
                x = x.replace(",", "")
            return float(x)

        # Only comma present -> likely decimal comma
        if "," in x and "." not in x:
            x = x.replace(".", "")
            x = x.replace(",", ".")
            return float(x)

        # Only dot present -> normal float
        return float(x)

    return s.apply(parse_one)


def load_price_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Date handling (covers "Date" or first unnamed column)
    if "Date" not in df.columns:
        df.rename(columns= {df.columns[0]: "Date"}, inplace= True)

    df["Date"] = pd.to_datetime(df["Date"], utc=True, errors="coerce").dt.tz_convert(None)
    df = df.dropna(subset= ["Date"]).sort_values("Date").set_index("Date")

    # Make sure price columns are numeric
    for col in ["Open", "High", "Low", "Close", "Adj Close"]:
        if col in df.columns:
            df[col] = _smart_to_float(df[col])

    if "Volume" in df.columns:
        df["Volume"] = pd.to_numeric(df["Volume"].astype(str).str.replace(",", "").str.replace(".", ""),
                                     errors= "coerce")

    # Drop rows where Close is missing (required for indicators)
    df = df.dropna(subset= ["Close"])
    return df


def merge_sentiment(price_df: pd.DataFrame, sent_df: pd.DataFrame) -> pd.DataFrame:
    df = price_df.join(sent_df, how= "left")
    df["FINBERT_SENT"] = df.get("FINBERT_SENT", 0.0).fillna(0.0)
    return df
