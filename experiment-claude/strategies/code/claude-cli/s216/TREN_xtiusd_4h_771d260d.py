import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (10, 40, "int"),
    "slow_ma": (50, 120, "int"),
    "atr_n": (7, 28, "int"),
    "vol_window": (30, 120, "int"),
    "exit_n": (10, 60, "int"),
}


def indicators(df, fast_ma, slow_ma, atr_n, vol_window, exit_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast = close.rolling(fast_ma).mean()
    slow = close.rolling(slow_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()
    atr_median = atr.rolling(vol_window).median()

    trailing_low = low.rolling(exit_n).min()

    out = pd.DataFrame(
        {
            "fast_ma": fast,
            "slow_ma": slow,
            "atr": atr,
            "atr_median": atr_median,
            "trailing_low": trailing_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fast_ma, slow_ma, atr_n, vol_window, exit_n):
    ind = indicators(df, fast_ma, slow_ma, atr_n, vol_window, exit_n)
    close = df["close"]

    fast = ind["fast_ma"]
    slow = ind["slow_ma"]
    atr = ind["atr"]
    atr_median = ind["atr_median"]
    trailing_low = ind["trailing_low"]

    fast_prev = fast.shift(1)
    slow_prev = slow.shift(1)

    cross_up = (fast_prev <= slow_prev) & (fast > slow)
    cross_down = (fast_prev >= slow_prev) & (fast < slow)

    range_expansion = atr > atr_median

    entries = cross_up & range_expansion
    exits = cross_down | (close < trailing_low.shift(1))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits