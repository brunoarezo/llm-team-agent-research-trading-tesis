import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 20, "int"),
    "slow_n": (20, 60, "int"),
    "k_range": (0.8, 2.5, "float"),
    "atr_n": (7, 25, "int"),
    "stop_n": (10, 40, "int"),
}


def indicators(df, fast_n, slow_n, k_range, atr_n, stop_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(fast_n).mean()
    sma_slow = close.rolling(slow_n).mean()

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

    bar_range = high - low
    range_ratio = bar_range / atr

    lowest_low = low.rolling(stop_n).min()

    out = pd.DataFrame(
        {
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "atr": atr,
            "bar_range": bar_range,
            "range_ratio": range_ratio,
            "lowest_low": lowest_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fast_n, slow_n, k_range, atr_n, stop_n):
    ind = indicators(df, fast_n, slow_n, k_range, atr_n, stop_n)

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]

    cross_up = (sma_fast > sma_slow) & (sma_fast.shift(1) <= sma_slow.shift(1))
    cross_down = (sma_fast < sma_slow) & (sma_fast.shift(1) >= sma_slow.shift(1))

    wide_range = ind["range_ratio"] > k_range

    entries = cross_up & wide_range

    stop_hit = df["close"] < ind["lowest_low"].shift(1)

    exits = cross_down | stop_hit

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits