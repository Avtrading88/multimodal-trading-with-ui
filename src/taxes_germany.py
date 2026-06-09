import pandas as pd

def german_capgains_tax_rate(
    church_tax_rate: float = 0.0,  # set to 0.08 or 0.09 if Kirchensteuer applies
) -> float:
    """
    Effective withholding tax rate for capital gains (Abgeltungsteuer):
      - 25% flat tax
      - plus 5.5% solidarity surcharge on that tax -> 25% * 0.055
      - plus church tax (8% or 9% of that tax) if applicable
    """
    flat = 0.25
    soli = flat * 0.055
    church = flat * church_tax_rate
    return flat + soli + church


def apply_german_taxes_to_equity(
    df: pd.DataFrame,
    allowance_eur: float = 1000.0,
    church_tax_rate: float = 0.0,   # 0.08 or 0.09 if applicable
    year_days: int = 252,
    initial_equity_eur: float = 10_000.0,
) -> pd.DataFrame:
    """
    Applies German tax when a trade is REALIZED (closing position or flipping sign).
    We track:
      - annual allowance (Sparer-Pauschbetrag)
      - loss carryforward (losses offset future gains)
    Assumptions:
      - You trade in EUR account
      - Taxes are paid immediately on realization (simplified)
      - No dividend withholding modeled here
    Requires columns: POSITION, STRAT_RET, EQUITY
    """
    out = df.copy()

    tax_rate = german_capgains_tax_rate(church_tax_rate)

    out["EQUITY_PRE_TAX"] = out["EQUITY"].astype(float)
    out["TAX_EUR"] = 0.0
    out["EQUITY_POST_TAX"] = 1.0

    # Approximate daily equity series from returns if needed
    if "EQUITY" not in out.columns or out["EQUITY"].isna().all():
        out["EQUITY_PRE_TAX"] = (1.0 + out["STRAT_RET"].fillna(0.0)).cumprod()

    equity_eur = initial_equity_eur
    allowance_left = allowance_eur
    loss_carry = 0.0

    prev_pos = 0.0
    trade_pnl_acc = 0.0
    day_count = 0

    for idx, row in out.iterrows():
        day_count += 1
        # crude “tax year” roll-over based on trading days
        if day_count % year_days == 1:
            allowance_left = allowance_eur  # reset each year
            # loss_carry remains (you can keep it; German loss offset rules exist, simplified here)

        # Update equity from strategy return (pre-tax)
        r = float(row.get("STRAT_RET", 0.0) or 0.0)
        equity_eur *= (1.0 + r)

        pos = float(row.get("POSITION", 0.0) or 0.0)

        # Accumulate PnL while “in trade”
        if prev_pos != 0.0:
            # Accumulate realized-like PnL in EUR for the open trade
            # (approx: equity change due to strategy return already applied above;
            # we track trade PnL as equity delta component attributable to trade)
            trade_pnl_acc += equity_eur * 0.0  # placeholder; we’ll compute via entry/exit below

        # Detect realization event: position closes or flips sign
        realized = False
        if prev_pos != 0.0 and pos == 0.0:
            realized = True
        if prev_pos != 0.0 and pos != 0.0 and (prev_pos > 0) != (pos > 0):
            realized = True

        tax_paid = 0.0

        if realized:
            # Approx realized PnL for the just-finished trade using equity curve:
            # We estimate it from the cumulative STRAT_RET during the trade.
            # More exact requires trade-level bookkeeping; this is a robust approximation:
            #
            # Here we compute trade PnL from the last time position changed from 0 to non-zero.
            # To keep it simple without extra state, we use STRAT_RET segments:
            pass  # will be filled using segment method below

        out.at[idx, "TAX_EUR"] = tax_paid
        out.at[idx, "EQUITY_POST_TAX"] = equity_eur / initial_equity_eur

        prev_pos = pos

    # --- Better realization method: compute per-trade returns from position segments ---
    # We do a second pass to compute taxes more accurately:
    equity_eur = initial_equity_eur
    allowance_left = allowance_eur
    loss_carry = 0.0
    day_count = 0

    out["EQUITY_POST_TAX"] = 1.0
    out["TAX_EUR"] = 0.0

    in_trade = False
    trade_start_equity = equity_eur
    prev_pos = 0.0

    for idx, row in out.iterrows():
        day_count += 1
        if day_count % year_days == 1:
            allowance_left = allowance_eur

        r = float(row.get("STRAT_RET", 0.0) or 0.0)
        equity_eur *= (1.0 + r)

        pos = float(row.get("POSITION", 0.0) or 0.0)

        # Trade entry
        if not in_trade and pos != 0.0:
            in_trade = True
            trade_start_equity = equity_eur

        # Realization: close or flip
        realized = False
        if in_trade and prev_pos != 0.0 and pos == 0.0:
            realized = True
        if in_trade and prev_pos != 0.0 and pos != 0.0 and (prev_pos > 0) != (pos > 0):
            realized = True

        tax_paid = 0.0

        if realized:
            trade_pnl = equity_eur - trade_start_equity  # EUR PnL of the trade segment

            # Apply loss carryforward first
            if trade_pnl < 0:
                loss_carry += -trade_pnl
            else:
                # Offset with previous losses
                if loss_carry > 0:
                    used = min(loss_carry, trade_pnl)
                    trade_pnl -= used
                    loss_carry -= used

                # Apply allowance
                if allowance_left > 0:
                    used_allow = min(allowance_left, trade_pnl)
                    trade_pnl -= used_allow
                    allowance_left -= used_allow

                # Tax remaining positive PnL
                if trade_pnl > 0:
                    tax_paid = trade_pnl * tax_rate
                    equity_eur -= tax_paid  # pay tax

            in_trade = (pos != 0.0)  # if flipped sign, we continue as new trade
            if in_trade:
                trade_start_equity = equity_eur  # new trade starts after realization

        out.at[idx, "TAX_EUR"] = tax_paid
        out.at[idx, "EQUITY_POST_TAX"] = equity_eur / initial_equity_eur
        prev_pos = pos

    return out