import pandas as pd
import numpy as np

PARAM_SPACE = {
    "L": (40, 160, "int"),
    "slope_lb_div": (3, 6, "int"),
    "p": (3, 15, "int"),
    "m": (10, 60, "int"),
}


def indicators(df, L, slope_lb_div, p, m):
    close = df["close"]

    sma_L = close.rolling(L).mean()
    slope_lb = max(int(L // slope_lb_div), 1)
    sma_L_lagged = sma_L.shift(slope_lb)
    sma_slope = sma_L - sma_L_lagged

    close_p_ago = close.shift(p)
    pullback = close - close_p_ago

    dist_to_sma = close - sma_L

    out = pd.DataFrame(index=df.index)
    out["sma_L"] = sma_L
    out["sma_slope"] = sma_slope
    out["pullback"] = pullback
    out["dist_to_sma"] = dist_to_sma
    return out


def generate_signals(df, L, slope_lb_div, p, m):
    close = df["close"]
    ind = indicators(df, L, slope_lb_div, p, m)

    carry_intact = (close > ind["sma_L"]) & (ind["sma_slope"] > 0)
    shallow_pullback = close < close.shift(p)
    above_sma = close > ind["sma_L"]

    entries = carry_intact & shallow_pullback & above_sma
    entries = entries.fillna(False)

    rolling_max_prev_p = close.shift(1).rolling(p).max()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_barrier = np.nan

    close_vals = close.values
    sma_vals = ind["sma_L"].values
    barrier_vals = rolling_max_prev_p.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            cond_breakout = (not np.isnan(entry_barrier)) and (close_vals[i] > entry_barrier)
            cond_time = bars_held >= m
            cond_break_carry = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
            if cond_breakout or cond_time or cond_break_carry:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_barrier = np.nan
        else:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                entry_barrier = barrier_vals[i]

    return entries, exits