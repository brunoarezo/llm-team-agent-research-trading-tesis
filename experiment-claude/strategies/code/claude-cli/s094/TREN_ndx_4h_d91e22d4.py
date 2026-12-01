import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (10, 40, "int"),
    "slow_n": (50, 150, "int"),
    "slope_n": (5, 40, "int"),
    "atr_n": (7, 28, "int"),
    "atr_mult": (1.0, 4.0, "float"),
}


def indicators(df, fast_n, slow_n, slope_n, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    fast_ma = close.rolling(fast_n).mean()
    slow_ma = close.rolling(slow_n).mean()

    slow_ma_lag = slow_ma.shift(slope_n)
    slope = (slow_ma / slow_ma_lag) - 1.0

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    stop_line = slow_ma - atr_mult * atr

    out = pd.DataFrame(
        {
            "fast_ma": fast_ma,
            "slow_ma": slow_ma,
            "slope": slope,
            "atr": atr,
            "stop_line": stop_line,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fast_n, slow_n, slope_n, atr_n, atr_mult):
    ind = indicators(df, fast_n, slow_n, slope_n, atr_n, atr_mult)

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    slope = ind["slope"]
    stop_line = ind["stop_line"]
    close = df["close"]

    fast_above_slow = fast_ma > slow_ma
    fast_above_slow_prev = fast_above_slow.shift(1)

    cross_up = fast_above_slow & (~fast_above_slow_prev.astype(bool))
    cross_down = (~fast_above_slow) & fast_above_slow_prev.astype(bool)

    entries = cross_up & (slope > 0)
    exits = cross_down | (close < stop_line)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits