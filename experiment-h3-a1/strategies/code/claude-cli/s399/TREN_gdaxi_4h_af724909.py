import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_len": (15, 70, "int"),
    "exit_len": (5, 25, "int"),
    "slope_len": (30, 160, "int"),
    "slope_lag": (5, 35, "int"),
}


def indicators(df, donchian_len, exit_len, slope_len, slope_lag):
    close = df["close"]

    donchian_high = close.shift(1).rolling(donchian_len).max()
    donchian_low_exit = close.shift(1).rolling(exit_len).min()

    sma_slope = close.rolling(slope_len).mean()
    sma_slope_lagged = sma_slope.shift(slope_lag)
    slope = sma_slope - sma_slope_lagged

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_slope"] = sma_slope
    out["sma_slope_lagged"] = sma_slope_lagged
    out["slope"] = slope
    return out


def generate_signals(df, donchian_len, exit_len, slope_len, slope_lag):
    close = df["close"]
    ind = indicators(df, donchian_len, exit_len, slope_len, slope_lag)

    breakout_up = close > ind["donchian_high"]
    slope_positive = ind["slope"] > 0

    entries = (breakout_up & slope_positive).fillna(False)

    breakdown = close < ind["donchian_low_exit"]
    slope_not_positive = ~slope_positive

    exits = (breakdown | slope_not_positive).fillna(False)

    return entries, exits