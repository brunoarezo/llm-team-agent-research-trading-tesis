import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),
    "slow_n": (20, 80, "int"),
    "pull_n": (3, 15, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, fast_n, slow_n, pull_n, hold_max):
    close = df["close"]

    fast_ma = close.rolling(fast_n).mean()
    slow_ma = close.rolling(slow_n).mean()
    trend_up = fast_ma > slow_ma

    rolling_low = close.rolling(pull_n).min()
    rolling_high = close.rolling(pull_n).max()
    is_pullback_low = close <= rolling_low
    above_slow = close > slow_ma

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["trend_up"] = trend_up.astype(float)
    out["rolling_low"] = rolling_low
    out["rolling_high"] = rolling_high
    out["is_pullback_low"] = is_pullback_low.astype(float)
    out["above_slow"] = above_slow.astype(float)
    return out


def generate_signals(df, fast_n, slow_n, pull_n, hold_max):
    close = df["close"]
    ind = indicators(df, fast_n, slow_n, pull_n, hold_max)

    trend_up = ind["trend_up"] > 0.5
    is_pullback_low = ind["is_pullback_low"] > 0.5
    above_slow = ind["above_slow"] > 0.5
    slow_ma = ind["slow_ma"]
    rolling_high = ind["rolling_high"]

    entries = trend_up & is_pullback_low & above_slow
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    close_vals = close.values
    slow_ma_vals = slow_ma.values
    rolling_high_vals = rolling_high.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            cond_target = close_vals[i] > rolling_high_vals[i] if not np.isnan(rolling_high_vals[i]) else False
            cond_time = bars_held >= hold_max
            cond_invalid = close_vals[i] < slow_ma_vals[i] if not np.isnan(slow_ma_vals[i]) else False

            if cond_target or cond_time or cond_invalid:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                continue

        if not in_position and entries_vals[i]:
            in_position = True
            entry_idx = i

    return entries, exits