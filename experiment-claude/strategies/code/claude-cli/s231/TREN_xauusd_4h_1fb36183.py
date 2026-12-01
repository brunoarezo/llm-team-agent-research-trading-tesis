import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 80, "int"),
    "fast_ma": (5, 40, "int"),
    "slow_ma": (20, 100, "int"),
    "exit_n": (5, 60, "int"),
}


def indicators(df, donchian_n, fast_ma, slow_ma, exit_n):
    close = df["close"]

    upper_channel = close.shift(1).rolling(donchian_n).max()
    lower_channel = close.shift(1).rolling(exit_n).min()

    fast_sma = close.rolling(fast_ma).mean()
    slow_sma = close.rolling(slow_ma).mean()
    ma_diff = fast_sma - slow_sma

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["fast_sma"] = fast_sma
    out["slow_sma"] = slow_sma
    out["ma_diff"] = ma_diff
    return out


def generate_signals(df, donchian_n, fast_ma, slow_ma, exit_n):
    close = df["close"]
    ind = indicators(df, donchian_n, fast_ma, slow_ma, exit_n)

    breakout_up = close > ind["upper_channel"]
    trend_up = ind["ma_diff"] > 0
    entries = (breakout_up & trend_up).fillna(False)

    breakout_down = close < ind["lower_channel"]
    ma_cross_down = ind["ma_diff"] < 0
    exits = (breakout_down | ma_cross_down).fillna(False)

    return entries, exits