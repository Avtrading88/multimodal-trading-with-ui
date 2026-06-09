import os
import re
import math
import torch
import numpy as np
import pandas as pd
import hashlib

from transformers import AutoTokenizer, AutoModelForSequenceClassification

from finbert_sentiment import finbert_score, finbert_best_batch_size

BEST_FINBERT_BS = None

CACHE_DIR = "data/cache"
os.makedirs(CACHE_DIR, exist_ok= True)

def _hash_text(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()

def _get_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# Optional sentiment models
# FinBERT: your existing finbert_score() from finbert_sentiment.py
# Twitter model: "cardiffnlp/twitter-roberta-base-sentiment-latest" (optional)

FIN_CONTEXT = [
    "earnings",
    "guidance",
    "revenue",
    "margin",
    "profit",
    "loss",
    "cash",
    "debt",
    "buy",
    "sell",
    "upgrade",
    "downgrade",
    "sec",
    "dividend",
    "forecast",
    "outlook",
    "beat",
    "miss",
    "valuation",
    "pt",
    "price target",
    "lawsuit",
    "recall",
    "investigation"
]

# Basic spam heuristics
CASHTAG_RE = re.compile(r"\$[A-Z]{1,6}")
HASHTAG_RE = re.compile(r"#\w+")
URL_RE = re.compile(r"http[s]?://\S+")

def count_cashtags(text: str) -> int:
    return len(CASHTAG_RE.findall(text.upper()))

def count_hashtags(text: str) -> int:
    return len(HASHTAG_RE.findall(text))

# Anti-Pump spam func
def is_ticker_dump(text: str) -> bool:
    # Many tickers + short text is often pump spam
    t = str(text)
    tickers = count_cashtags(t)
    return tickers >= 5 and len(t) < 280

def looks_spammy(text: str) -> bool:
    t = str(text)
    if count_hashtags(t) >= 10:
        return True
    if is_ticker_dump(t):
        return True
    return False

def contains_fin_context(text: str) -> bool:
    t = str(text).lower()
    return any(k in t for k in FIN_CONTEXT)

def keyword_relevant(text: str, company: str, ticker: str) -> bool:
    """
    Better than raw matching:
    - prefer $TICKER cashtag
    - allow company name mentions
    - if only 'ticker' appears, require finance context to reduce false positives
    """
    t = str(text)
    t_low = t.lower()
    company_lower = company.lower()
    ticker_upper = ticker.upper()

    has_cashtag = f"${ticker_upper}" in t.upper()
    has_company = company_lower in t_low

    # bare ticker (no $) is noisy; only accept it with finance context
    has_bare = re.search(rf"\b{re.escape(ticker.lower())}\b", t_low) is not None

    if has_cashtag or has_company:
        return True
    if has_bare and contains_fin_context(t):
        return True
    return False

def normalize_text_for_dupes(text: str) -> str:
    t = str(text).lower()
    t = URL_RE.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def exchange_timezone_for_ticker(ticker: str) -> str:
    # minimal mapping; add more as needed
    if ticker.upper().endswith(".DE") or ticker.upper().endswith(".F"):
        return "Europe/Berlin"
    return "America/New_York"

def bucket_session(ts_local: pd.Timestamp) -> str:
    """
    US-style sessions (works OK as approximation):
    - pre: 04:00-09:29
    - regular: 09:30-16:00
    - after: 16:01-20:00
    Everything else -> 'other'
    """
    if ts_local is pd.NaT:
        return "other"
    h = ts_local.hour
    m = ts_local.minute
    minutes = h * 60 + m
    if 4*60 <= minutes <= 9*60+29:
        return "pre"
    if 9*60+30 <= minutes <= 16*60:
        return "regular"
    if 16*60+1 <= minutes <= 20*60:
        return "after"
    return "other"

def _get_col(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def score_sentiment_ensemble(texts, use_finbert= True, use_twitter_roberta= False):
    """
    Returns a numpy array in [-1, +1].
    - FinBERT: pos - neg
    - Twitter-RoBERTa: pos - neg
    If both enabled: average.
    """
    scores = []

    # FinBERT
    if use_finbert:

        global BEST_FINBERT_BS
        if BEST_FINBERT_BS is None:
            BEST_FINBERT_BS = finbert_best_batch_size(max_length= 256, fp16= True)
            print(f"[FinBERT] Auto batch_size={BEST_FINBERT_BS}")

        s1 = finbert_score(
            list(map(str, texts)),
            batch_size=BEST_FINBERT_BS,
            max_length=256,
            fp16=True
        )
        scores.append(s1)

    # Twitter-RoBERTa (optional)
    if use_twitter_roberta:
        model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
        device = _get_device()

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.to(device)
        model.eval()

        @torch.no_grad()
        def infer(batch, fp16= True):
            enc = tokenizer(
                batch,
                truncation= True,
                padding= True,
                return_tensors= "pt",
                max_length= 128
            )
            enc = {k: v.to(device) for k, v in enc.items()}

            use_amp = bool(fp16 and device.type == "cuda")
            if use_amp:
                with torch.amp.autocast(device_type= "cuda"):
                    logits = model(**enc).logits
            else:
                logits = model(**enc).logits

            probs = torch.softmax(logits, dim= 1).detach().float().cpu().numpy()
            # labels: [neg, neu, pos]
            return probs[:, 2] - probs[:, 0]

        arr = []
        batch_size = 64 if device.type == "cuda" else 32
        texts_list = list(map(str, texts))
        for i in range(0, len(texts_list), batch_size):
            arr.append(infer(texts_list[i:i + batch_size]))
        s2 = np.concatenate(arr)
        scores.append(s2)

    # IMPORTANT: return the combined score
    if not scores:
        return np.zeros(len(texts), dtype= float)

    if len(scores) == 1:
        return scores[0]

    return np.mean(np.vstack(scores), axis= 0)

def normalize_stocktwits_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Renames common StockTwits column names into our expected schema:
    text, created_at, likes, user
    """
    out = df.copy()

    rename_map = {}
    # Text/body/message
    for c in ["text", "body", "message", "content"]:
        if c in out.columns:
            rename_map[c] = "text"
            break

    # Time
    for c in ["created_at", "date", "datetime", "timestamp", "createdAt"]:
        if c in out.columns:
            rename_map[c] = "created_at"
            break

    # Likes
    for c in ["likes", "like_count", "likes_count", "favs", "favorites"]:
        if c in out.columns:
            rename_map[c] = "likes"
            break

    # User
    for c in ["user", "user_id", "username", "author"]:
        if c in out.columns:
            rename_map[c] = "user"
            break

    out = out.rename(columns= rename_map)

    # Ensure required columns exist
    if "text" not in out.columns:
        raise ValueError(f"Could not find a text/body column in StockTwits df. Columns: {list(df.columns)}")
    if "created_at" not in out.columns:
        raise ValueError(f"Could not find a time column in StockTwits df. Columns: {list(df.columns)}")

    # If likes missing, create zeros
    if "likes" not in out.columns:
        out["likes"] = 0

    # If user missing, create dummy
    if "user" not in out.columns:
        out["user"] = "unknown"

    return out


def build_daily_tweet_features(
    tweets_df: pd.DataFrame,
    ticker: str,
    company_name: str,
    min_likes: int = 10,            # keep more data (coverage)
    elite_likes: int = 100,         # your "≥100 likes" concept
    max_tickers_in_tweet: int = 6,  # spam control
    max_hashtags: int = 10,
    max_tweets_per_user_per_day: int = 50,  # bot-ish heuristic
    use_finbert: bool = True,
    use_twitter_roberta: bool = False,
    baseline_subtract_market: bool = True
) -> pd.DataFrame:
    """
    Returns a daily dataframe indexed by Date with many tweet features.

    Works even if the dataset column names differ: i try common candidates.
    """
    df = tweets_df.copy()

    # find columns robustly
    text_col = _get_col(df, ["text", "tweet", "content"])
    time_col = _get_col(df, ["created_at", "date", "datetime", "timestamp"])
    likes_col = _get_col(df, ["likes", "favorite_count", "faves", "likeCount"])
    retweets_col = _get_col(df, ["retweets", "retweet_count", "rtCount"])
    replies_col = _get_col(df, ["replies", "reply_count"])
    user_col = _get_col(df, ["user", "username", "author", "screen_name", "user_id"])

    if text_col is None or time_col is None:
        raise ValueError(f"Could not find required columns. Have columns: {list(df.columns)}")

    df[text_col] = df[text_col].astype(str)
    df[time_col] = pd.to_datetime(df[time_col], errors= "coerce", utc= True)
    df = df.dropna(subset= [time_col])

    # likes/rt/replies default to 0 if missing
    if likes_col is None:
        df["__likes"] = 0
        likes_col = "__likes"
    else:
        df[likes_col] = pd.to_numeric(df[likes_col], errors= "coerce").fillna(0).astype(int)

    if retweets_col is None:
        df["__rts"] = 0
        rts_col = "__rts"
    else:
        df[retweets_col] = pd.to_numeric(df[retweets_col], errors= "coerce").fillna(0).astype(int)

    if replies_col is None:
        df["__replies"] = 0
        replies_col = "__replies"
    else:
        df[replies_col] = pd.to_numeric(df[replies_col], errors= "coerce").fillna(0).astype(int)

    # Relevance filter (keywords)
    df = df[df[text_col].apply(lambda x: keyword_relevant(x, company_name, ticker))]

    # Drop spam
    df = df[~df[text_col].apply(looks_spammy)]
    df = df[df[text_col].apply(lambda x: count_cashtags(x) <= max_tickers_in_tweet)]
    df = df[df[text_col].apply(lambda x: count_hashtags(x) <= max_hashtags)]

    # Duplicates (copy/paste news feeds)
    df["__norm_text"] = df[text_col].apply(normalize_text_for_dupes)
    df = df.drop_duplicates(subset= ["__norm_text", time_col])

    # Timezone alignment + session bucket
    timezone = exchange_timezone_for_ticker(ticker)
    df["ts_local"] = df[time_col].dt.tz_convert(timezone)
    df["session"] = df["ts_local"].apply(bucket_session)

    # Define "trade date" as:
    # - regular/after tweets count for SAME calendar date
    # - pre-market tweets count for SAME date (if trading at open, i can also map pre to that date)
    df["Date"] = df["ts_local"].dt.date
    df["Date"] = pd.to_datetime(df["Date"])

    # Bot-ish filter: extreme posting frequency per user/day
    if user_col is not None:
        g_ud = df.groupby([user_col, "Date"]).size().rename("n")
        keep_users = g_ud[g_ud <= max_tweets_per_user_per_day].index
        df = df.set_index([user_col, "Date"]).loc[keep_users].reset_index()

    # Engagement filter (coverage)
    df = df[df[likes_col] >= min_likes]

    # If no tweets left after filtering, return empty frame with expected columns
    EXPECTED = [
        "T_SENT_W", "T_SENT_MEAN", "T_SENT_STD",
        "T_COUNT", "T_ELITE_COUNT", "T_LIKES_SUM", "T_ENG_WSUM",
        "T_POS_SHARE", "T_NEG_SHARE", "T_TOP10_SENT",
        "MKT_SENT_W", "MKT_COUNT", "T_SENT_REL",
        "T_COUNT_MA20", "T_COUNT_SD20", "T_COUNT_Z", "T_SPIKE",
        "T_SENT_REL_CHG"
    ]

    if len(df) == 0:
        empty = pd.DataFrame(columns= EXPECTED)
        empty.index.name = "Date"
        return empty

    # Sentiment scoring
    df["sent"] = score_sentiment_ensemble(
        df[text_col].tolist(),
        use_finbert= use_finbert,
        use_twitter_roberta= use_twitter_roberta
    )

    # Engagement weighting: make ">=100 likes" matter without killing coverage
    # w = log1p(likes + 2*retweets + replies)
    # Make sure engagement columns exist even if HF dataset doesn't provide them
    if likes_col is None:
        df["__likes"] = 0
        likes_col = "__likes"

    if retweets_col is None:
        df["__retweets"] = 0
        retweets_col = "__retweets"

    if replies_col is None:
        df["__replies"] = 0
        replies_col = "__replies"

    # Convert to numeric
    df[likes_col] = pd.to_numeric(df[likes_col], errors= "coerce").fillna(0).astype(int)
    df[retweets_col] = pd.to_numeric(df[retweets_col], errors= "coerce").fillna(0).astype(int)
    df[replies_col] = pd.to_numeric(df[replies_col], errors= "coerce").fillna(0).astype(int)

    # Engagement weighting (works even if retweets/replies are missing)
    df["w"] = np.log1p(df[likes_col] + 2 * df[retweets_col] + df[replies_col])

    # Elite tweets flag (original requirement)
    df["elite"] = (df[likes_col] >= elite_likes).astype(int)

    # Daily aggregation for the stock
    def wavg(g, val_col, w_col):
        v = pd.to_numeric(g[val_col], errors= "coerce")
        w = pd.to_numeric(g[w_col], errors= "coerce")

        m = v.notna() & w.notna() & (w > 0)
        if m.sum() == 0:
            return 0.0

        return float(np.average(v[m].to_numpy(), weights= w[m].to_numpy()))

    df["sent"] = pd.to_numeric(df["sent"], errors= "coerce")
    df["w"] = pd.to_numeric(df["w"], errors= "coerce").fillna(0.0)

    daily = df.groupby("Date").apply(lambda x: pd.Series({
        # core sentiment
        "T_SENT_W": wavg(x, "sent", "w"),
        "T_SENT_MEAN": float(x["sent"].mean()),
        "T_SENT_STD": float(x["sent"].std(ddof= 0)),

        # attention
        "T_COUNT": int(len(x)),
        "T_ELITE_COUNT": int(x["elite"].sum()),
        "T_LIKES_SUM": int(x[likes_col].sum()),
        "T_ENG_WSUM": float(x["w"].sum()),

        # polarity shares
        "T_POS_SHARE": float((x["sent"] > 0.1).mean()),
        "T_NEG_SHARE": float((x["sent"] < -0.1).mean()),

        # top-k engagement sentiment (viral focus)
        "T_TOP10_SENT": float(x.sort_values("w", ascending= False).head(10)["sent"].mean()) if len(x) else 0.0,
    }))

    # Market baseline sentiment (avoid "market mood leakage")
    if baseline_subtract_market:
        # compute baseline over ALL tweets for each day (same cleaning steps, but no keyword filter)
        base = tweets_df.copy()
        base_text_col = _get_col(base, ["text", "tweet", "content"])
        base_time_col = _get_col(base, ["created_at", "date", "datetime", "timestamp"])
        base_likes_col = _get_col(base, ["likes", "favorite_count", "faves", "likeCount"])
        base_retweets_col = _get_col(base, ["retweets", "retweet_count", "rtCount"])
        base_replies_col = _get_col(base, ["replies", "reply_count"])

        if base_text_col and base_time_col:
            base[base_text_col] = base[base_text_col].astype(str)
            base[base_time_col] = pd.to_datetime(base[base_time_col], errors= "coerce", utc= True)
            base = base.dropna(subset= [base_time_col])

            if base_likes_col is None:
                base["__likes"] = 0
                base_likes_col = "__likes"
            else:
                base[base_likes_col] = pd.to_numeric(base[base_likes_col], errors= "coerce").fillna(0).astype(int)

            if base_retweets_col is None:
                base["__rts"] = 0
                base_retweets_col = "__rts"
            else:
                base[base_retweets_col] = pd.to_numeric(base[base_retweets_col], errors= "coerce").fillna(0).astype(int)

            if base_replies_col is None:
                base["__replies"] = 0
                base_replies_col = "__replies"
            else:
                base[base_replies_col] = pd.to_numeric(base[base_replies_col], errors= "coerce").fillna(0).astype(int)

            # Light spam filtering only (keep baseline broad)
            base = base[~base[base_text_col].apply(looks_spammy)]
            base["ts_local"] = base[base_time_col].dt.tz_convert(timezone)
            base["Date"] = pd.to_datetime(base["ts_local"].dt.date)

            # To keep runtime sane, sample baseline if dataset is massive
            if len(base) > 200_000:
                base = base.sample(200_000, random_state= 42)

            base["sent"] = score_sentiment_ensemble(base[base_text_col].tolist(), use_finbert= use_finbert, use_twitter_roberta= use_twitter_roberta)
            base["w"] = np.log1p(base[base_likes_col] + 2 * base[base_retweets_col] + base[base_replies_col])

            base_daily = base.groupby("Date").apply(lambda x: pd.Series({
                "MKT_SENT_W": wavg(x, "sent", "w"),
                "MKT_COUNT": int(len(x)),
            }))

            daily = daily.join(base_daily, how= "left")
            daily["MKT_SENT_W"] = daily["MKT_SENT_W"].fillna(0.0)
            daily["MKT_COUNT"] = daily["MKT_COUNT"].fillna(0)

            # relative sentiment
            daily["T_SENT_REL"] = daily["T_SENT_W"] - daily["MKT_SENT_W"]
        else:
            daily["T_SENT_REL"] = daily["T_SENT_W"]

    else:
        daily["T_SENT_REL"] = daily["T_SENT_W"]

    # Event-driven spikes: tweet volume z-score (rolling)
    daily["T_COUNT_MA20"] = daily["T_COUNT"].rolling(20).mean()
    daily["T_COUNT_SD20"] = daily["T_COUNT"].rolling(20).std(ddof= 0)
    daily["T_COUNT_Z"] = (daily["T_COUNT"] - daily["T_COUNT_MA20"]) / (daily["T_COUNT_SD20"].replace(0, np.nan))
    daily["T_SPIKE"] = (daily["T_COUNT_Z"] >= 2.0).astype(int)

    # Momentum features
    daily["T_SENT_REL_CHG"] = daily["T_SENT_REL"].diff()

    # Missing flag will be set after merge
    return daily