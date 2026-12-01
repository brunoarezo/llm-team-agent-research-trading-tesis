import pandas as pd
import numpy as np

PARAM_SPACE = {
    "brk_lb": (15, 250, "int"),
    "trend_lb": (50, 600, "int"),
    "max_hold": (20, 300, "int"),
}


def _spread(df_a, df_b):
    close_a = df_a["close"]
    close_b = df_b["close"].reindex(close_a.index).ffill()
    return np.log(close_a) - np.log(close_b)


def indicators(df_a, df_b, brk_lb, trend_lb, max_hold):
    spread = _spread(df_a, df_b)

    trend_ma = spread.rolling(trend_lb, min_periods=trend_lb).mean()

    # Rolling extremes of the PREVIOUS brk_lb bars (excluding the current bar),
    # so breakout comparisons never use the current bar's own value.
    prev_spread = spread.shift(1)
    roll_max = prev_spread.rolling(brk_lb, min_periods=brk_lb).max()
    roll_min = prev_spread.rolling(brk_lb, min_periods=brk_lb).min()

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["trend_ma"] = trend_ma
    out["roll_max_prev"] = roll_max
    out["roll_min_prev"] = roll_min
    return out


def generate_signals(df_a, df_b, brk_lb, trend_lb, max_hold):
    ind = indicators(df_a, df_b, brk_lb, trend_lb, max_hold)
    spread = ind["spread"]
    trend_ma = ind["trend_ma"]
    roll_max = ind["roll_max_prev"]
    roll_min = ind["roll_min_prev"]

    idx = spread.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = spread.notna() & trend_ma.notna() & roll_max.notna() & roll_min.notna()

    raw_long_entry = valid & (spread > roll_max) & (spread > trend_ma)
    raw_short_entry = valid & (spread < roll_min) & (spread < trend_ma)

    # Mutually exclusive by construction (spread cannot be simultaneously
    # above and below the previous-window max/min), but enforce explicitly.
    conflict = raw_long_entry & raw_short_entry
    raw_long_entry = raw_long_entry & ~conflict
    raw_short_entry = raw_short_entry & ~conflict

    # Exit condition: spread crosses trend_ma against the held position.
    cross_below_ma = valid & (spread < trend_ma)
    cross_above_ma = valid & (spread > trend_ma)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    spread_vals = spread.values
    trend_vals = trend_ma.values
    long_entry_vals = raw_long_entry.values
    short_entry_vals = raw_short_entry.values
    exit_long_vals = cross_below_ma.values
    exit_short_vals = cross_above_ma.values

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 1:
            bars_in_pos += 1
            if exit_long_vals[i] or bars_in_pos >= max_hold:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_short_vals[i] or bars_in_pos >= max_hold:
                xs[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if long_entry_vals[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif short_entry_vals[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short