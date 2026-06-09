import numpy as np
import pandas as pd
from config_trading import TRADING
from taxes_germany import apply_german_taxes_to_equity

def _bps_to_frac(bps: float) -> float:
    return bps / 10_000.0

ALLOWANCE_IN_EURO = 1000.0 # per Person and 2000 for two from one family
CHURCH_TAX_RATE = 0.0
INITIAL_EQUITY_EUR = 10_000.00
EPS_POS = TRADING.get("eps_pos", 0.05)  # 0.05 = 5% notional change threshold

def make_signals_realistic(out: pd.DataFrame, disable_trend_for= None, ticker= ""):
    """
    Realistic strategy:
      - classification P_UP creates a desired direction (+1/-1/0)
      - adaptive edge threshold (EDGE vs THR)
      - optional trend filter (can disable per ticker, e.g. ZIM)
      - position sizing by vol targeting
      - fees+slippage on turnover
      - cooldown to reduce churn
    """
    df = out.copy()

    # Trend filter (optional)
    use_trend = True
    if disable_trend_for and ticker in disable_trend_for:
        use_trend = False

    if use_trend:
        df["TREND"] = np.where(df["Close"] > df["SMA_50"], 1, -1)
    else:
        df["TREND"] = 1  # allow both sides without filter

    # Adaptive threshold
    df["EDGE"] = (df["P_UP"] - 0.5).abs()
    df["THR"] = TRADING["edge_thr"]  # e.g. 0.02 to 0.08

    # Liquidity/vol filter (simple)
    df["CAN_TRADE"] = (df["VOL_20"] >= TRADING["min_vol20"]).astype(int)

    # Desired direction with hysteresis (reduces flip-flopping)
    thr_enter = TRADING.get("thr_enter", TRADING["edge_thr"])
    thr_exit = TRADING.get("thr_exit", max(0.0, thr_enter - 0.02))

    state = 0  # -1 short, 0 flat, +1 long
    desired = np.zeros(len(df), dtype= float)

    for i, row in enumerate(df.itertuples()):
        p = row.P_UP
        can_trade = row.CAN_TRADE == 1
        trend = row.TREND

        if not can_trade:
            state = 0
        else:
            # If currently long, only exit when confidence fades enough or trend flips
            if state == 1:
                if (p <= 0.5 + thr_exit) or (trend != 1):
                    state = 0

            # If currently short, only exit when confidence fades enough or trend flips
            elif state == -1:
                if (p >= 0.5 - thr_exit) or (trend != -1):
                    state = 0

            # If flat, check entry conditions
            if state == 0:
                if (p >= 0.5 + thr_enter) and (trend == 1):
                    state = 1
                elif (p <= 0.5 - thr_enter) and (trend == -1):
                    state = -1

        desired[i] = state

    df["DESIRED_DIR"] = desired

    # Position sizing (vol targeting)
    # position_size = target_vol / current_vol, capped
    target_vol = TRADING["target_daily_vol"]
    pos = target_vol / (df["VOL_20"].replace(0, np.nan))
    pos = pos.clip(upper= TRADING["max_position"]).fillna(0.0)
    df["SIZE"] = pos

    # Freeze size while direction is unchanged (reduces turnover from vol drift)
    df["DIR"] = df["DESIRED_DIR"].replace(0, np.nan)
    df["SIZE_FROZEN"] = df["SIZE"].where(df["DIR"] != df["DIR"].shift(1)).ffill().fillna(0.0)
    df["TARGET_POS"] = df["DESIRED_DIR"] * df["SIZE_FROZEN"]

    df["TARGET_POS"] = df["DESIRED_DIR"] * df["SIZE"]
    df["TARGET_POS"] = df["TARGET_POS"].clip(-TRADING["max_position"], TRADING["max_position"])

    # Freeze size while direction unchanged (reduces turnover from vol drift)
    df["DIR"] = df["DESIRED_DIR"].replace(0, np.nan)
    df["SIZE_FROZEN"] = df["SIZE"].where(df["DIR"] != df["DIR"].shift(1)).ffill().fillna(0.0)
    df["TARGET_POS"] = df["DESIRED_DIR"] * df["SIZE_FROZEN"]
    df["TARGET_POS"] = df["TARGET_POS"].clip(-TRADING["max_position"], TRADING["max_position"])

    # Cooldown to reduce overtrading
    # Cooldown to reduce overtrading
    cooldown = int(TRADING["cooldown_days"])
    df["POSITION"] = 0.0
    last_change_idx = -10 ** 9
    current_pos = 0.0

    EPS_POS = TRADING.get("eps_pos", 0.05)  # 0.05 = 5% notional change threshold

    for i, (idx, row) in enumerate(df.iterrows()):
        desired_pos = float(row["TARGET_POS"])

        # During cooldown: hold current position
        if i - last_change_idx < cooldown:
            df.at[idx, "POSITION"] = current_pos
            continue

        # Only change position if the difference is meaningful
        if abs(desired_pos - current_pos) > EPS_POS:
            current_pos = desired_pos
            last_change_idx = i

        df.at[idx, "POSITION"] = current_pos

    # Trading costs on turnover
    fee = _bps_to_frac(TRADING["fee_bps"])
    slip = _bps_to_frac(TRADING["slippage_bps"])
    cost_per_turnover = fee + slip  # per side approximation

    df["TURNOVER"] = (df["POSITION"] - df["POSITION"].shift(1)).abs().fillna(0.0)
    df["COST"] = df["TURNOVER"] * cost_per_turnover

    # Strategy returns (enter next day)
    df["STRAT_RET"] = df["POSITION"] * df["Y_NEXT_RET"] - df["COST"]
    df["EQUITY"] = (1 + df["STRAT_RET"].fillna(0.0)).cumprod()

    # Drawdown protection
    df["PEAK"] = df["EQUITY"].cummax()
    df["DD"] = df["EQUITY"] / df["PEAK"] - 1.0

    # Go flat when strategy drawdown gets too high
    risk_off = df["DD"] < -0.20
    df.loc[risk_off, "POSITION"] = 0.0

    # Recalculate returns after risk-off
    df["TURNOVER"] = (df["POSITION"] - df["POSITION"].shift(1)).abs().fillna(0.0)
    df["COST"] = df["TURNOVER"] * cost_per_turnover
    df["STRAT_RET"] = df["POSITION"] * df["Y_NEXT_RET"] - df["COST"]
    df["EQUITY"] = (1 + df["STRAT_RET"].fillna(0.0)).cumprod()

    # Helpful diagnostics
    df["SIGNAL"] = np.sign(df["POSITION"]).astype(int)

    # If you apply taxes and want after-tax equity:
    if "EQUITY_POST_TAX" in df.columns and df["EQUITY_POST_TAX"].notna().any():
        df["EQUITY"] = df["EQUITY_POST_TAX"]
    # else: keep the pre-tax df["EQUITY"] you already computed

    # Apply German taxes (optional)
    df = apply_german_taxes_to_equity(
        df,
        allowance_eur= ALLOWANCE_IN_EURO,  # singles; set 2000.0 for joint
        church_tax_rate= CHURCH_TAX_RATE,  # set 0.08 or 0.09 if Kirchensteuer applies
        initial_equity_eur= INITIAL_EQUITY_EUR  # pick your starting capital
    )

    # If tax module produced after-tax equity, use it; otherwise keep pre-tax equity
    if "EQUITY_POST_TAX" in df.columns and df["EQUITY_POST_TAX"].notna().any():
        df["EQUITY"] = df["EQUITY_POST_TAX"]

    return df

def perf_realistic(df: pd.DataFrame):
    r = df["STRAT_RET"].dropna()
    if len(r) < 10:
        return {"cagr": float("nan"),         # If CAGR is negative, your trading rules/costs are beating your edge.
                "ann_vol": float("nan"),      # Annualized volatility of the strategy returns.
                "sharpe": float("nan"),       # Risk-adjusted return (higher is better).
                "max_drawdown": float("nan"), # Worst peak-to-trough equity drop.
                "turnover": float("nan"),     # How much you trade (roughly how much of the portfolio you rotate per year). This is a big deal because costs scale with turnover.
                "avg_trade_ret": float("nan"),# Estimate average per-trade return
                "n_days": int(len(r))}

    # CAGR from equity curve
    n_days = len(r)
    years = n_days / 252.0
    cagr = df["EQUITY"].iloc[-1] ** (1/years) - 1 if years > 0 else float("nan")

    ann_vol = r.std() * np.sqrt(252)
    sharpe = (r.mean() / (r.std() + 1e-12)) * np.sqrt(252)
    maxdd = (df["EQUITY"] / df["EQUITY"].cummax() - 1).min()

    turnover = df["TURNOVER"].mean() * 252  # annualized average turnover
    hit_rate = (r > 0).mean()

    # Approx avg trade return: when position changes from 0 to non-zero, track until back to 0 or change sign
    trade_rets = []
    in_trade = False
    acc = 1.0
    prev_pos = 0.0
    for _, row in df.dropna(subset= ["STRAT_RET"]).iterrows():
        pos = row["POSITION"]
        if not in_trade and pos != 0:
            in_trade = True
            acc = 1.0
        if in_trade:
            acc *= (1 + row["STRAT_RET"])
        if in_trade and (pos == 0 or np.sign(pos) != np.sign(prev_pos) and prev_pos != 0):
            trade_rets.append(acc - 1)
            in_trade = False
        prev_pos = pos
    avg_trade_ret = float(np.mean(trade_rets)) if trade_rets else 0.0

    return {
        "cagr": float(cagr),
        "ann_vol": float(ann_vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(maxdd),
        "turnover": float(turnover),
        "avg_trade_ret": float(avg_trade_ret),
        "n_days": int(n_days),
    }
