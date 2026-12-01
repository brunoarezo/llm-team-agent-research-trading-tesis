import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "ma_long": (50, 250, "int"),
    "slope_n": (5, 40, "int"),
    "exit_n": (5, 40, "int"),
}


def indicators(df, donchian_n, ma_long, slope_n, exit_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.shift(1).rolling(donchian_n).max()
    donchian_low_exit = low.shift(1).rolling(exit_n).min()

    ma = close.rolling(ma_long).mean()
    ma_ref = ma.shift(slope_n)
    ma_slope = ma - ma_ref

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["ma_long"] = ma
    out["ma_ref"] = ma_ref
    out["ma_slope"] = ma_slope
    return out


def generate_signals(df, donchian_n, ma_long, slope_n, exit_n):
    ind = indicators(df, donchian_n, ma_long, slope_n, exit_n)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    slope_up = ind["ma_slope"] > 0

    entries = (breakout & slope_up).fillna(False)

    exits = (close < ind["donchian_low_exit"]).fillna(False)

    return entries, exits