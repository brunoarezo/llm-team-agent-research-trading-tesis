import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_window": (20, 300, "int"),
    "entry_mult": (0.15, 3.0, "float"),
    "vol_window": (20, 300, "int"),
    "max_hold_bars": (10, 200, "int"),
}


def indicators(df_a, df_b, ma_window, entry_mult, vol_window, max_hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    spread_ma = spread.rolling(window=ma_window, min_periods=ma_window).mean()
    spread_std = spread.rolling(window=vol_window, min_periods=vol_window).std()

    diff = spread - spread_ma
    threshold = entry_mult * spread_std

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["spread_ma"] = spread_ma
    out["spread_std"] = spread_std
    out["diff"] = diff
    out["threshold"] = threshold

    return out


def generate_signals(df_a, df_b, ma_window, entry_mult, vol_window, max_hold_bars):
    ind = indicators(df_a, df_b, ma_window, entry_mult, vol_window, max_hold_bars)

    diff = ind["diff"]
    threshold = ind["threshold"]
    valid = diff.notna() & threshold.notna()

    cheap = valid & (diff > threshold)
    expensive = valid & (diff < -threshold)

    diff_prev = diff.shift(1)
    cross_down = (diff_prev > 0) & (diff <= 0)
    cross_up = (diff_prev < 0) & (diff >= 0)

    n = len(diff)
    entries_long = pd.Series(False, index=diff.index)
    exits_long = pd.Series(False, index=diff.index)
    entries_short = pd.Series(False, index=diff.index)
    exits_short = pd.Series(False, index=diff.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    diff_vals = diff.values
    valid_vals = valid.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values
    cross_down_vals = cross_down.values
    cross_up_vals = cross_up.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        if position == 0:
            if cheap_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if cross_down_vals[i] or bars_in_pos >= max_hold_bars:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if cross_up_vals[i] or bars_in_pos >= max_hold_bars:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short