import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 80, "int"),
    "exit_n": (10, 50, "int"),
    "slope_n": (20, 80, "int"),
    "slope_lag": (5, 30, "int"),
}


def indicators(df, donchian_n, exit_n, slope_n, slope_lag):
    close = df["close"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    donchian_low = close.shift(1).rolling(exit_n).min()

    sma_slope = close.rolling(slope_n).mean()
    sma_slope_ref = sma_slope.shift(slope_lag)
    slope = sma_slope - sma_slope_ref

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["sma_slope"] = sma_slope
    out["sma_slope_ref"] = sma_slope_ref
    out["slope"] = slope
    return out


def generate_signals(df, donchian_n, exit_n, slope_n, slope_lag):
    ind = indicators(df, donchian_n, exit_n, slope_n, slope_lag)
    close = df["close"]

    entries = (close > ind["donchian_high"]) & (ind["slope"] > 0)
    exits = (close < ind["donchian_low"]) | (close < ind["sma_slope"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits