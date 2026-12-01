import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_len": (20, 80, "int"),
    "ma_slow": (30, 120, "int"),
    "slope_lb": (10, 60, "int"),
    "exit_len": (10, 50, "int"),
}


def indicators(df, don_len, ma_slow, slope_lb, exit_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(don_len).max().shift(1)
    donchian_low_exit = low.rolling(exit_len).min().shift(1)

    sma_slow = close.rolling(ma_slow).mean()
    sma_slow_prev = sma_slow.shift(slope_lb)
    slope = sma_slow - sma_slow_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_slow"] = sma_slow
    out["sma_slow_prev"] = sma_slow_prev
    out["slope"] = slope
    return out


def generate_signals(df, don_len, ma_slow, slope_lb, exit_len):
    ind = indicators(df, don_len, ma_slow, slope_lb, exit_len)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    slope_positive = ind["slope"] > 0

    entries = (breakout & slope_positive).fillna(False)

    exit_trailing = close < ind["donchian_low_exit"]
    exit_below_ma = close < ind["sma_slow"]

    exits = (exit_trailing | exit_below_ma).fillna(False)

    return entries, exits