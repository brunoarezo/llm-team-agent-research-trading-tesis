import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "slow_ma": (30, 150, "int"),
    "slope_n": (5, 40, "int"),
    "fast_ma": (5, 40, "int"),
}


def indicators(df, don_n, slow_ma, slope_n, fast_ma):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.shift(1).rolling(window=don_n, min_periods=don_n).max()
    donchian_low = low.shift(1).rolling(window=don_n, min_periods=don_n).min()

    slow_ma_series = close.rolling(window=slow_ma, min_periods=slow_ma).mean()
    slow_ma_prev = slow_ma_series.shift(slope_n)
    slow_ma_slope = slow_ma_series - slow_ma_prev

    fast_ma_series = close.rolling(window=fast_ma, min_periods=fast_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["slow_ma"] = slow_ma_series
    out["slow_ma_slope"] = slow_ma_slope
    out["fast_ma"] = fast_ma_series

    return out


def generate_signals(df, don_n, slow_ma, slope_n, fast_ma):
    ind = indicators(df, don_n, slow_ma, slope_n, fast_ma)
    close = df["close"]

    entries = (close > ind["donchian_high"]) & (ind["slow_ma_slope"] > 0)
    exits = (close < ind["fast_ma"]) | (close < ind["donchian_low"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits