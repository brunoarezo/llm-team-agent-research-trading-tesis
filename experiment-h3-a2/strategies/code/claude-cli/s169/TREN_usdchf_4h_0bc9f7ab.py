import pandas as pd
import numpy as np

PARAM_SPACE = {
    "D": (30, 80, "int"),
    "D_out": (10, 40, "int"),
    "M": (100, 300, "int"),
    "slope_lookback": (10, 40, "int"),
}


def indicators(df, D, D_out, M, slope_lookback):
    close = df["close"]

    donchian_high_prev = close.shift(1).rolling(window=D, min_periods=D).max()
    donchian_low_out_prev = close.shift(1).rolling(window=D_out, min_periods=D_out).min()

    sma_m = close.rolling(window=M, min_periods=M).mean()
    sma_m_shifted = sma_m.shift(slope_lookback)
    sma_m_slope = sma_m - sma_m_shifted

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_out_prev"] = donchian_low_out_prev
    out["sma_m"] = sma_m
    out["sma_m_shifted"] = sma_m_shifted
    out["sma_m_slope"] = sma_m_slope

    return out


def generate_signals(df, D, D_out, M, slope_lookback):
    ind = indicators(df, D, D_out, M, slope_lookback)
    close = df["close"]

    breakout_up = close > ind["donchian_high_prev"]
    slope_positive = ind["sma_m_slope"] > 0

    entries = (breakout_up & slope_positive).fillna(False)

    breakdown = close < ind["donchian_low_out_prev"]
    below_sma = close < ind["sma_m"]

    exits = (breakdown | below_sma).fillna(False)

    return entries, exits