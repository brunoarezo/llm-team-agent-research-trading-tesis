import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (8, 30, "int"),
    "ma_slow": (30, 100, "int"),
    "slope_window": (5, 25, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_fast, ma_slow, slope_window, hold_max):
    close = df["close"]
    open_ = df["open"]

    fast_ma = close.rolling(ma_fast).mean()
    slow_ma = close.rolling(ma_slow).mean()

    slow_ma_shifted = slow_ma.shift(slope_window)
    slow_slope = (slow_ma - slow_ma_shifted) / slope_window

    uptrend = (fast_ma > slow_ma) & (slow_slope > 0)
    shallow_pullback = (close < fast_ma) & (close > slow_ma)
    resumed = close > open_

    fast_ma_prev_max = fast_ma.shift(1).rolling(ma_fast).max()

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["slow_slope"] = slow_slope
    out["uptrend"] = uptrend.astype(float)
    out["shallow_pullback"] = shallow_pullback.astype(float)
    out["resumed"] = resumed.astype(float)
    out["fast_ma_prev_max"] = fast_ma_prev_max
    return out


def generate_signals(df, ma_fast, ma_slow, slope_window, hold_max):
    close = df["close"]
    open_ = df["open"]

    fast_ma = close.rolling(ma_fast).mean()
    slow_ma = close.rolling(ma_slow).mean()

    slow_ma_shifted = slow_ma.shift(slope_window)
    slow_slope = (slow_ma - slow_ma_shifted) / slope_window

    uptrend = (fast_ma > slow_ma) & (slow_slope > 0)
    shallow_pullback = (close < fast_ma) & (close > slow_ma)
    resumed = close > open_

    entries = uptrend & shallow_pullback & resumed
    entries = entries.fillna(False)

    fast_ma_prev_max = fast_ma.shift(1).rolling(ma_fast).max()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    close_vals = close.values
    slow_ma_vals = slow_ma.values
    fast_ma_prev_max_vals = fast_ma_prev_max.values
    entries_vals = entries.values

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            target = fast_ma_prev_max_vals[entry_idx]
            structure_broken = (not np.isnan(slow_ma_vals[i])) and (close_vals[i] < slow_ma_vals[i])
            target_hit = (not np.isnan(target)) and (close_vals[i] > target)
            time_exit = bars_held >= hold_max

            if structure_broken or target_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                if entries_vals[i]:
                    in_position = True
                    entry_idx = i

    return entries, exits