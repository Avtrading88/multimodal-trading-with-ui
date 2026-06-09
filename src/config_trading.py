TRADING = {
    # Costs (round-trip will be roughly 2x each side if applied per trade side)
    "fee_bps": 2,          # 0.02% per trade side
    "slippage_bps": 5,    # 0.05% per trade side
    "max_leverage": 1.0,   # keep 1.0 unless you explicitly want leverage

    # Risk sizing
    "target_daily_vol": 0.007,   # target ~1% daily vol
    "max_position": 0.55,        # cap position size (1.0 = 100% notional)

    # Trade filters
    "min_vol20": 0.003,         # don't trade if 20d vol < 0.5% (too quiet)
    "cooldown_days": 7,        # wait after a position change (reduces churn)
    "eps_pos": 0.01,             # 5% notional change threshold

    # Probability thresholds (start moderate)
    # "p_long": 0.53,
    # "p_short": 0.47,

    # hysteresis
    "thr_enter": 0.045,   # enter at 0.53 / 0.47 because of threshold = 50
    "thr_exit": 0.02,    # exit at 0.51 / 0.49  because of threshold = 50

    # keep as fallback default (optional)
    "edge_thr": 0.045,

}
