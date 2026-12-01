import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 30, "int"),
    "ma_slow": (20, 100, "int"),
    "slope_n": (3, 20, "int"),
    "atr_mult": (1.0, 4.0, "float"),
}


def indicators(df, ma_fast, ma_slow, slope_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast_ma = close.rolling(window=ma_fast, min_periods=ma_fast).mean()
    slow_ma = close.rolling(window=ma_slow, min_periods=ma_slow).mean()

    slow_ma_slope = slow_ma - slow_ma.shift(slope_n)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    stop_level = slow_ma - atr_mult * atr14

    out = pd.DataFrame(
        {
            "fast_ma": fast_ma,
            "slow_ma": slow_ma,
            "slow_ma_slope": slow_ma_slope,
            "atr14": atr14,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_fast, ma_slow, slope_n, atr_mult):
    ind = indicators(df, ma_fast, ma_slow, slope_n, atr_mult)

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    slope = ind["slow_ma_slope"]
    stop_level = ind["stop_level"]
    close = df["close"]

    fast_prev = fast_ma.shift(1)
    slow_prev = slow_ma.shift(1)

    cross_up = (fast_prev <= slow_prev) & (fast_ma > slow_ma)
    cross_down = (fast_prev >= slow_prev) & (fast_ma < slow_ma)

    entries = cross_up & (slope > 0)
    exits = cross_down | (close < stop_level)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits