import re
import numpy as np
import pandas as pd

from finbert_sentiment import finbert_score

CASHTAG_RE = re.compile(r"\$[A-Z]{1,6}")
URL_RE = re.compile(r"http[s]?://\S+")
HASHTAG_RE = re.compile(r"#\w+")

FIN_CONTEXT = [
    "earnings","guidance","revenue","margin","profit","loss","buy","sell",
    "upgrade","downgrade","sec","dividend","forecast","outlook","beat","miss",
    "lawsuit","recall","investigation","rating","price target"
]

def _get_col(df, names):
    for n in names:
        if n in df.columns:
            return n
    return None

def normalize_text(t: str) -> str:
    t = str(t).lower()
    t = URL_RE.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def count_cashtags(t: str) -> int:
    return len(CASHTAG_RE.findall(str(t).upper()))

def count_hashtags(t: str) -> int:
    return len(HASHTAG_RE.findall(str(t)))

def looks_spammy(t: str) -> bool:
    # ticker dump / hashtag spam
    return count_cashtags(t) >= 6 or count_hashtags(t) >= 10

def has_fin_context(t: str) -> bool:
    tl = str(t).lower()
    return any(k in tl for k in FIN_CONTEXT)

def relevant(text: str, ticker: str, company: str):
    t = str(text)
    tl = t.lower()
    ticker_u = ticker.upper()
    company_l = company.lower()

    # Strong: cashtag
    if f"${ticker_u}" in t.upper():
        return True
    # Medium: company name
    if company_l in tl:
        return True
    # Weak: bare ticker needs finance context
    if re.search(rf"\b{re.escape(ticker.lower())}\b", tl) and has_fin_context(t):
        return True
    return False

def score_finbert(texts):
    return finbert_score(list(map(str, texts)))  # [-1,+1]

def to_exchange_time_zone(ticker: str) -> str:
    if ticker.upper().endswith(".DE"):
        return "Europe/Berlin"
    return "America/New_York"

def bucket_session(ts_local: pd.Timestamp) -> str:
    if ts_local is pd.NaT:
        return "other"
    minutes = ts_local.hour * 60 + ts_local.minute
    if 4*60 <= minutes <= 9*60+29:
        return "pre"
    if 9*60+30 <= minutes <= 16*60:
        return "regular"
    if 16*60+1 <= minutes <= 20*60:
        return "after"
    return "other"

def build_social_daily(
    sources: list[pd.DataFrame],
    ticker: str,
    company: str,
    min_engagement: int = 5,
    elite_threshold: int = 100,
    baseline_subtract_market: bool = True,
) -> pd.DataFrame:

    # Unify schema from multiple sources
    all_df = []
    for df in sources:
        d = df.copy()

        text_col = _get_col(d, ["text", "body", "message", "content"])
        time_col = _get_col(d, ["created_at", "date", "datetime", "timestamp"])
        likes_col = _get_col(d, ["likes", "favorite_count", "likeCount"])
        rts_col = _get_col(d, ["retweets", "retweet_count"])
        user_col = _get_col(d, ["user_id", "user", "username", "author"])

        if text_col is None or time_col is None:
            continue

        d["text"] = d[text_col].astype(str)
        d["created_at"] = pd.to_datetime(d[time_col], errors= "coerce", utc= True)
        d = d.dropna(subset= ["created_at"])

        # engagement fields (missing -> 0)
        d["likes"] = pd.to_numeric(d[likes_col], errors= "coerce").fillna(0).astype(int) if likes_col else 0
        d["retweets"] = pd.to_numeric(d[rts_col], errors= "coerce").fillna(0).astype(int) if rts_col else 0
        d["user_id"] = d[user_col].astype(str) if user_col else "na"

        all_df.append(d[["created_at","text","likes","retweets","user_id"]])

    if not all_df:
        return pd.DataFrame()

    df = pd.concat(all_df, ignore_index= True)

    # Filtering
    df = df[df["text"].apply(lambda x: relevant(x, ticker, company))]
    df = df[~df["text"].apply(looks_spammy)]
    df["norm"] = df["text"].apply(normalize_text)
    df = df.drop_duplicates(subset= ["norm", "created_at"])

    print(df)
    # Engagement cutoff (coverage)
    df = df[(df["likes"] + 2*df["retweets"]) >= min_engagement]

    # If nothing left, return empty but with expected columns
    cols = [
        "S_SENT_REL","S_SENT_W","S_COUNT","S_ELITE_COUNT","S_ENG_WSUM",
        "S_POS_SHARE","S_NEG_SHARE","S_SENT_STD","S_TOP10_SENT",
        "S_COUNT_Z","S_SPIKE","S_SENT_REL_CHG"
    ]
    if len(df) == 0:
        out = pd.DataFrame(columns= cols)
        out.index.name = "Date"
        return out

    # Time alignment
    tz = to_exchange_time_zone(ticker)
    df["ts_local"] = df["created_at"].dt.tz_convert(tz)
    df["session"] = df["ts_local"].apply(bucket_session)
    df["Date"] = pd.to_datetime(df["ts_local"].dt.date)

    # Sentiment
    df["sent"] = score_finbert(df["text"].tolist())

    # Weights: log1p(likes + 2 * retweets), still works if likes= 0
    df["w"] = np.log1p(df["likes"] + 2*df["retweets"])
    df["elite"] = (df["likes"] >= elite_threshold).astype(int)

    def wavg(x):
        ww = x["w"].to_numpy()
        vv = x["sent"].to_numpy()
        return float(np.average(vv, weights= ww)) if ww.sum() > 0 else float(np.mean(vv))

    daily = df.groupby("Date").apply(lambda x: pd.Series({
        "S_SENT_W": wavg(x),
        "S_COUNT": int(len(x)),
        "S_ELITE_COUNT": int(x["elite"].sum()),
        "S_ENG_WSUM": float(x["w"].sum()),
        "S_POS_SHARE": float((x["sent"] > 0.1).mean()),
        "S_NEG_SHARE": float((x["sent"] < -0.1).mean()),
        "S_SENT_STD": float(x["sent"].std()),
        "S_TOP10_SENT": float(x.sort_values("w", ascending= False).head(10)["sent"].mean()),
    }))

    # Market baseline normalization (stock - market mood)
    if baseline_subtract_market:
        # baseline from *all* posts (no ticker filter) – sample to keep it fast
        base = pd.concat(all_df, ignore_index= True)
        base = base[~base["text"].apply(looks_spammy)]
        if len(base) > 200_000:
            base = base.sample(200_000, random_state= 42)

        base["created_at"] = pd.to_datetime(base["created_at"], utc= True, errors= "coerce")
        base = base.dropna(subset= ["created_at"])
        base["ts_local"] = base["created_at"].dt.tz_convert(tz)
        base["Date"] = pd.to_datetime(base["ts_local"].dt.date)
        base["sent"] = score_finbert(base["text"].tolist())
        base["w"] = np.log1p(base["likes"] + 2*base["retweets"])

        base_daily = base.groupby("Date").apply(lambda x: pd.Series({
            "MKT_SENT_W": float(np.average(x["sent"], weights= x["w"])) if x["w"].sum() > 0 else float(x["sent"].mean())
        }))

        daily = daily.join(base_daily, how= "left")
        daily["MKT_SENT_W"] = daily["MKT_SENT_W"].fillna(0.0)
        daily["S_SENT_REL"] = daily["S_SENT_W"] - daily["MKT_SENT_W"]
    else:
        daily["S_SENT_REL"] = daily["S_SENT_W"]

    # Spikes + momentum
    daily["S_COUNT_MA20"] = daily["S_COUNT"].rolling(20).mean()
    daily["S_COUNT_SD20"] = daily["S_COUNT"].rolling(20).std()
    daily["S_COUNT_Z"] = (daily["S_COUNT"] - daily["S_COUNT_MA20"]) / daily["S_COUNT_SD20"].replace(0, np.nan)
    daily["S_SPIKE"] = (daily["S_COUNT_Z"] >= 2.0).astype(int)
    daily["S_SENT_REL_CHG"] = daily["S_SENT_REL"].diff()

    return daily[cols]
