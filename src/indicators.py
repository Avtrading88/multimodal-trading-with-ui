import pandas as pd
import numpy as np

def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower= 0)
    loss = -delta.clip(upper= 0)

    avg_gain = gain.ewm(alpha= 1/period, adjust= False).mean()
    avg_loss = loss.ewm(alpha= 1/period, adjust= False).mean()

    rs = avg_gain / (avg_loss.replace(0, np.nan))
    rsi = 100 - (100 / (1 + rs))
    return rsi

def compute_atr(df: pd.DataFrame, period) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis= 1).max(axis= 1)

    atr = tr.ewm(alpha= 1/period, adjust= False).mean()
    return atr

def add_indicators(df: pd.DataFrame, rsi_period= 14, sma_short= 20, sma_long= 50, atr_period= 14) -> pd.DataFrame:
    df = df.copy()

    df["VOLUME_Z"] = (
            df["Volume"] - df["Volume"].rolling(60).mean()
    ) / df["Volume"].rolling(60).std()

    df["VOLUME_Z"] = df["VOLUME_Z"].replace([np.inf, -np.inf], np.nan).fillna(0)
    df["VOLUME_SPIKE"] = (df["VOLUME_Z"] > 2.5).astype(int)

    df["RET_1D"] = df["Close"].pct_change()
    df["RET_1D_RAW"] = df["RET_1D"]
    df["RET_1D"] = df["RET_1D"].clip(-0.08, 0.08)

    df["VOL_20"] = df["RET_1D"].rolling(20).std()

    df["SMA_20"] = df["Close"].rolling(sma_short).mean()
    df["SMA_50"] = df["Close"].rolling(sma_long).mean()

    df["RSI_14"] = compute_rsi(df["Close"], rsi_period)
    df["RSI_CHG"] = df["RSI_14"].diff()

    # Extra technical features
    df["SMA20_SLOPE"] = df["SMA_20"].diff()
    df["PX_SMA20_DIST"] = (df["Close"] / df["SMA_20"]) - 1.0
    df["PX_SMA50_DIST"] = (df["Close"] / df["SMA_50"]) - 1.0

    # ATR and ATR as % of close
    if {"High","Low","Close"}.issubset(df.columns):
        df["ATR_14"] = compute_atr(df, atr_period)
        df["ATR_PCT"] = df["ATR_14"] / df["Close"]
    else:
        df["ATR_14"] = np.nan
        df["ATR_PCT"] = np.nan

    return df
