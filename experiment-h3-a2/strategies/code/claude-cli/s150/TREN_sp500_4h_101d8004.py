import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "sma_long": (50, 200, "int"),
    "slope_lag": (5, 40, "int"),
    "sma_short": (5, 40, "int"),
}


def indicators(df, donchian_n, sma_long, slope_lag, sma_short):
    high = df["high"]
    close = df["close"]

    donchian_high = high.rolling(donchian_n).max().shift(1)
    ma_long = close.rolling(sma_long).mean()
    ma_long_ref = ma_long.shift(slope_lag)
    ma_long_slope = ma_long - ma_long_ref
    ma_short = close.rolling(sma_short).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["ma_long"] = ma_long
    out["ma_long_ref"] = ma_long_ref
    out["ma_long_slope"] = ma_long_slope
    out["ma_short"] = ma_short
    return out


def generate_signals(df, donchian_n, sma_long, slope_lag, sma_short):
    ind = indicators(df, donchian_n, sma_long, slope_lag, sma_short)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    slope_up = ind["ma_long_slope"] > 0
    slope_down = ind["ma_long_slope"] < 0

    entries = (breakout & slope_up).fillna(False)

    exit_short_ma = close < ind["ma_short"]
    exits = (exit_short_ma | slope_down).fillna(False)

    return entries, exits