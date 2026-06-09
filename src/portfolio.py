import numpy as np
import pandas as pd

def _normalize_weights(w: pd.Series) -> pd.Series:
    s = float(w.abs().sum())
    if s <= 1e-12:
        return w * 0.0
    return w / s

def build_portfolio(
    per_ticker: dict[str, pd.DataFrame],
    weighting: str = "equal",            # "equal" or "inv_vol"
    max_gross: float = 1.0,              # cap sum(|weights|)
    max_weight: float = 0.35,            # per-asset cap
    use_intersection_dates: bool = True, # True = only dates where all tickers exist
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    per_ticker: dict[ticker] -> df with index=Date and columns including STRAT_RET
    Optional for inv_vol weighting: df['VOL_20'] or df['ann_vol'] style measure.

    Returns:
      portfolio_df: Date-indexed with PORT_RET, EQUITY, GROSS, N_ACTIVE
      weights_df:   Date-indexed columns=tickers with final daily weights
    """
    # --- 1) align returns ---
    rets = []
    for tkr, df in per_ticker.items():
        d = df.copy()
        if "Date" in d.columns:
            d["Date"] = pd.to_datetime(d["Date"])
            d = d.set_index("Date")
        d.index = pd.to_datetime(d.index)

        if "STRAT_RET" not in d.columns:
            raise ValueError(f"{tkr} missing STRAT_RET")

        rets.append(d[["STRAT_RET"]].rename(columns={"STRAT_RET": tkr}))

    R = pd.concat(rets, axis=1).sort_index()

    if use_intersection_dates:
        R = R.dropna(how="any")
    else:
        R = R.fillna(0.0)

    # --- 2) compute weights ---
    idx = R.index
    tickers = list(R.columns)

    if weighting == "equal":
        W = pd.DataFrame(index=idx, columns=tickers, data=1.0 / len(tickers))

    elif weighting == "inv_vol":
        # need a vol proxy per ticker per day; use VOL_20 if present, else rolling std of STRAT_RET
        vols = []
        for tkr, df in per_ticker.items():
            d = df.copy()
            if "Date" in d.columns:
                d["Date"] = pd.to_datetime(d["Date"])
                d = d.set_index("Date")
            d.index = pd.to_datetime(d.index)
            d = d.reindex(idx)

            if "VOL_20" in d.columns:
                v = d["VOL_20"].astype(float)
            else:
                v = d["STRAT_RET"].astype(float).rolling(20).std().replace(0, np.nan)

            vols.append(v.rename(tkr))

        V = pd.concat(vols, axis=1)
        inv = 1.0 / (V.replace(0, np.nan))
        inv = inv.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        # normalize by abs-sum each day
        W = inv.apply(_normalize_weights, axis=1)
    else:
        raise ValueError("weighting must be 'equal' or 'inv_vol'")

    # --- 3) caps + gross leverage control ---
    # cap individual weights
    W = W.clip(lower=-max_weight, upper=max_weight)

    # enforce max gross (sum abs weights)
    gross = W.abs().sum(axis=1).replace(0, np.nan)
    scale = (max_gross / gross).clip(upper=1.0).fillna(0.0)
    W = W.mul(scale, axis=0)

    # --- 4) portfolio return & equity ---
    port_ret = (W * R).sum(axis=1)
    equity = (1.0 + port_ret.fillna(0.0)).cumprod()

    portfolio_df = pd.DataFrame(
        {
            "PORT_RET": port_ret,
            "EQUITY": equity,
            "GROSS": W.abs().sum(axis=1),
            "N_ACTIVE": (W.abs() > 1e-6).sum(axis=1),
        },
        index=idx,
    )

    return portfolio_df, W