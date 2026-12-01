import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "ma_n": (10, 60, "int"),
    "slope_lag": (3, 20, "int"),
    "exit_n": (5, 40, "int"),
}


def indicators(df, donchian_n, ma_n, slope_lag, exit_n):
    close = df["close"]

    donchian_high = df["high"].rolling(donchian_n).max().shift(1)
    donchian_low_exit = df["low"].rolling(exit_n).min().shift(1)

    ma = close.rolling(ma_n).mean()
    ma_lagged = ma.shift(slope_lag)
    ma_slope = ma - ma_lagged

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["ma"] = ma
    out["ma_lagged"] = ma_lagged
    out["ma_slope"] = ma_slope
    return out


def generate_signals(df, donchian_n, ma_n, slope_lag, exit_n):
    close = df["close"]

    ind = indicators(df, donchian_n, ma_n, slope_lag, exit_n)

    breakout = close > ind["donchian_high"]
    above_ma = close > ind["ma"]
    rising_ma = ind["ma_slope"] > 0

    entries = breakout & above_ma & rising_ma
    entries = entries.fillna(False)

    exit_structure = close < ind["donchian_low_exit"]
    exit_below_ma = close < ind["ma"]

    exits = exit_structure | exit_below_ma
    exits = exits.fillna(False)

    return entries, exits