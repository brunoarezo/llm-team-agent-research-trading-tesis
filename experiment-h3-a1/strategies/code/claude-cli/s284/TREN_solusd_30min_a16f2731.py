import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (20, 100, "int"),
    "exit_n": (10, 60, "int"),
    "slow_n": (20, 120, "int"),
    "slope_n": (3, 30, "int"),
}


def indicators(df, don_n, exit_n, slow_n, slope_n):
    close = df["close"]

    donchian_high = close.shift(1).rolling(window=don_n, min_periods=don_n).max()
    donchian_low_exit = close.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    sma_slow = close.rolling(window=slow_n, min_periods=slow_n).mean()
    sma_slow_prev = sma_slow.shift(slope_n)
    slope = sma_slow - sma_slow_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_slow"] = sma_slow
    out["sma_slow_shifted"] = sma_slow_prev
    out["slope"] = slope

    return out


def generate_signals(df, don_n, exit_n, slow_n, slope_n):
    close = df["close"]
    ind = indicators(df, don_n, exit_n, slow_n, slope_n)

    breakout_up = close > ind["donchian_high"]
    slope_positive = ind["slope"] > 0
    slope_negative = ind["slope"] < 0
    breakdown_exit = close < ind["donchian_low_exit"]

    entries = breakout_up & slope_positive
    exits = breakdown_exit | slope_negative

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits