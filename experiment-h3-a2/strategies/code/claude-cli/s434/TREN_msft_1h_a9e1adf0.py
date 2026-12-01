import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_fast": (5, 25, "int"),
    "ema_slow": (30, 180, "int"),
    "slope_bars": (5, 35, "int"),
    "hold_bars": (14, 70, "int"),
}


def indicators(df, ema_fast, ema_slow, slope_bars, hold_bars):
    close = df["close"]

    ema_fast_s = close.ewm(span=ema_fast, adjust=False).mean()
    ema_slow_s = close.ewm(span=ema_slow, adjust=False).mean()
    ema_slow_shifted = ema_slow_s.shift(slope_bars)
    slope = ema_slow_s - ema_slow_shifted

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast_s
    out["ema_slow"] = ema_slow_s
    out["ema_slow_slope"] = slope
    out["diff"] = ema_fast_s - ema_slow_s
    return out


def generate_signals(df, ema_fast, ema_slow, slope_bars, hold_bars):
    close = df["close"]

    ema_fast_s = close.ewm(span=ema_fast, adjust=False).mean()
    ema_slow_s = close.ewm(span=ema_slow, adjust=False).mean()
    ema_slow_shifted = ema_slow_s.shift(slope_bars)

    above = ema_fast_s > ema_slow_s
    above_prev = above.shift(1).fillna(False)
    fresh_cross = above & (~above_prev)

    slope_up = ema_slow_s > ema_slow_shifted

    raw_entry = fresh_cross & slope_up
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    raw_entry_arr = raw_entry.values
    close_arr = close.values
    ema_slow_arr = ema_slow_s.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            broke = close_arr[i] < ema_slow_arr[i]
            timed_out = bars_held >= hold_bars
            if broke or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits