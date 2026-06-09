import os
import pandas as pd

IN_PATH = "data/raw/AAPL_pre_processed.csv"      # <-- your downloaded Kaggle file
OUT_PATH = "data/social/stocktwits_raw.csv"        # <-- what your pipeline already uses
TARGET_SYMBOL = "AAPL"                             # <-- Apple ticker to keep (optional)

# Candidate column names we might see in Kaggle files
TEXT_COLS = ["text", "body", "message", "content", "tweet"]
DATE_COLS = ["created_at", "date", "datetime", "timestamp", "created", "time"]
LIKE_COLS = ["likes", "like_count", "favorites", "favorite_count", "bullish_votes", "bearish_votes"]
USER_COLS = ["user", "username", "author", "screen_name"]
ID_COLS   = ["id", "message_id", "post_id"]
SYMBOL_COLS = ["symbol", "ticker", "stock", "stock_symbol"]

def pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None

def main():
    df = pd.read_csv(IN_PATH)

    text_c   = pick_col(df, TEXT_COLS)
    date_c   = pick_col(df, DATE_COLS)
    likes_c  = pick_col(df, LIKE_COLS)
    user_c   = pick_col(df, USER_COLS)
    id_c     = pick_col(df, ID_COLS)
    sym_c    = pick_col(df, SYMBOL_COLS)

    if text_c is None or date_c is None:
        raise ValueError(
            f"Can't find required columns. Found columns: {list(df.columns)}\n"
            f"Need at least one of {TEXT_COLS} for text and one of {DATE_COLS} for date."
        )

    out = pd.DataFrame()
    out["text"] = df[text_c].astype(str)
    out["created_at"] = pd.to_datetime(df[date_c], errors= "coerce", utc=True).dt.tz_convert(None)

    # likes/user/id are optional in your pipeline, but nice to have:
    out["likes"] = df[likes_c] if likes_c else 0
    out["user"] = df[user_c].astype(str) if user_c else "unknown"
    out["id"] = df[id_c] if id_c else range(len(df))

    # If Kaggle file contains ticker/symbol, filter to Apple:
    if sym_c:
        out["symbol"] = df[sym_c].astype(str).str.upper()
        out = out[out["symbol"] == TARGET_SYMBOL]

    out = out.dropna(subset=["created_at"])
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out.to_csv(OUT_PATH, index=False)

    print("Saved:", OUT_PATH)
    print("Rows:", len(out))
    print("Columns:", list(out.columns))

if __name__ == "__main__":
    main()
