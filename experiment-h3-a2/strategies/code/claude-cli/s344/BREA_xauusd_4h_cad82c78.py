import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 80, "int"),
    "ma_long": (50, 150, "int"),
    "slope_lag": (5, 30, "int"),
    "exit_n": (10, 40, "int"),
}


def indicators(df, donchian_n, ma_long, slope_lag, exit_n):
    close = df["close"]

    donchian_high_prev = close.shift(1).rolling(donchian_n).max()
    donchian_low_prev = close.shift(1).rolling(exit_n).min()

    ma = close.rolling(ma_long).mean()
    ma_shifted = ma.shift(slope_lag)
    ma_slope = ma - ma_shifted

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_prev"] = donchian_low_prev
    out["ma_long"] = ma
    out["ma_shifted"] = ma_shifted
    out["ma_slope"] = ma_slope

    return out


def generate_signals(df, donchian_n, ma_long, slope_lag, exit_n):
    ind = indicators(df, donchian_n, ma_long, slope_lag, exit_n)
    close = ind["close"]

    breakout = close > ind["donchian_high_prev"]
    above_ma = close > ind["ma_long"]
    positive_slope = ind["ma_slope"] > 0

    entries = breakout & above_ma & positive_slope
    entries = entries.fillna(False)

    exit_breakdown = close < ind["donchian_low_prev"]
    exit_below_ma = close < ind["ma_long"]

    exits = exit_breakdown | exit_below_ma
    exits = exits.fillna(False)

    return entries, exits