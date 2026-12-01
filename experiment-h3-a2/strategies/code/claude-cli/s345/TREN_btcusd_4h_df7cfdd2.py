import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (5, 30, "int"),
    "slow_ma": (20, 100, "int"),
    "slope_lookback": (3, 20, "int"),
    "trail_bars": (5, 40, "int"),
}


def indicators(df, fast_ma, slow_ma, slope_lookback, trail_bars):
    close = df["close"]

    fast = close.rolling(fast_ma).mean()
    slow = close.rolling(slow_ma).mean()
    slow_prev = slow.shift(slope_lookback)
    slope_positive = slow > slow_prev
    trail_low = df["low"].rolling(trail_bars).min()

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast
    out["slow_ma"] = slow
    out["slow_ma_prev"] = slow_prev
    out["slope_positive"] = slope_positive.astype(float)
    out["trail_low"] = trail_low
    return out


def generate_signals(df, fast_ma, slow_ma, slope_lookback, trail_bars):
    close = df["close"]

    fast = close.rolling(fast_ma).mean()
    slow = close.rolling(slow_ma).mean()
    slow_prev = slow.shift(slope_lookback)
    slope_positive = slow > slow_prev

    fast_prev = fast.shift(1)
    slow_prev_bar = slow.shift(1)

    cross_up = (fast_prev <= slow_prev_bar) & (fast > slow)
    cross_down = (fast_prev >= slow_prev_bar) & (fast < slow)

    entries = cross_up & slope_positive
    entries = entries.fillna(False)

    trail_low = df["low"].rolling(trail_bars).min()
    trail_low_prev = trail_low.shift(1)

    exit_trail = close < trail_low_prev
    exit_cross = cross_down

    exits = (exit_trail | exit_cross).fillna(False)

    return entries, exits