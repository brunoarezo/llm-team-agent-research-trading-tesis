import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (100, 220, "int"),
    "ma_corta": (20, 80, "int"),
    "ruptura_n": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "vol_lookback": (150, 350, "int"),
}


def indicators(df, ma_larga, ma_corta, ruptura_n, atr_n, vol_lookback):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_larga = close.rolling(ma_larga, min_periods=ma_larga).mean()
    sma_corta = close.rolling(ma_corta, min_periods=ma_corta).mean()

    highest_prev = high.rolling(ruptura_n, min_periods=ruptura_n).max().shift(1)
    lowest_prev = low.rolling(ruptura_n, min_periods=ruptura_n).min().shift(1)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_norm = atr / close

    atr_norm_median = atr_norm.rolling(vol_lookback, min_periods=vol_lookback).median()

    out = pd.DataFrame(
        {
            "sma_larga": sma_larga,
            "sma_corta": sma_corta,
            "highest_prev": highest_prev,
            "lowest_prev": lowest_prev,
            "atr": atr,
            "atr_norm": atr_norm,
            "atr_norm_median": atr_norm_median,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_larga, ma_corta, ruptura_n, atr_n, vol_lookback):
    ind = indicators(df, ma_larga, ma_corta, ruptura_n, atr_n, vol_lookback)
    close = df["close"]

    trend_up = close > ind["sma_larga"]
    breakout = close > ind["highest_prev"]
    vol_contained = ind["atr_norm"] < ind["atr_norm_median"]

    entries = trend_up & breakout & vol_contained
    entries = entries.fillna(False)

    exit_ma = close < ind["sma_corta"]
    exit_breakdown = close < ind["lowest_prev"]
    exits = exit_ma | exit_breakdown
    exits = exits.fillna(False)

    return entries, exits