import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 60, "int"),
    "ma_long": (30, 100, "int"),
    "slope_lb": (5, 30, "int"),
    "exit_n": (5, 25, "int"),
}


def indicators(df, donchian_n, ma_long, slope_lb, exit_n):
    close = df["close"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    exit_low = close.shift(1).rolling(exit_n).min()
    ma = close.rolling(ma_long).mean()
    ma_prev = ma.shift(slope_lb)
    ma_slope = ma - ma_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["exit_low"] = exit_low
    out["ma_long"] = ma
    out["ma_long_lagged"] = ma_prev
    out["ma_slope"] = ma_slope
    out["close"] = close
    return out


def generate_signals(df, donchian_n, ma_long, slope_lb, exit_n):
    close = df["close"]

    ind = indicators(df, donchian_n, ma_long, slope_lb, exit_n)

    breakout = close > ind["donchian_high"]
    slope_up = ind["ma_slope"] > 0
    above_ma = close > ind["ma_long"]

    entries_signal = breakout & slope_up & above_ma
    entries = entries_signal.shift(1, fill_value=False)

    exit_channel = close < ind["exit_low"]
    exit_ma = close < ind["ma_long"]
    exits_signal = exit_channel | exit_ma
    exits = exits_signal.shift(1, fill_value=False)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits