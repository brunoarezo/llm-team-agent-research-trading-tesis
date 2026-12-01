import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_n": (12, 72, "int"),
    "act_lookback": (30, 200, "int"),
    "act_mult": (0.8, 2.5, "float"),
    "exit_n": (5, 30, "int"),
}


def indicators(df, breakout_n, act_lookback, act_mult, exit_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Máximo de los máximos de las breakout_n barras anteriores, excluyendo la actual
    prior_highest_high = high.shift(1).rolling(window=breakout_n, min_periods=breakout_n).max()

    # Mediana del volumen de las últimas act_lookback barras, excluyendo la actual
    vol_median = volume.shift(1).rolling(window=act_lookback, min_periods=act_lookback).median()
    act_ratio = volume / vol_median

    # Mínimo de los mínimos de las últimas exit_n barras, excluyendo la actual
    prior_lowest_low = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    # Media móvil simple de exit_n cierres
    sma_exit = close.rolling(window=exit_n, min_periods=exit_n).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_highest_high"] = prior_highest_high
    out["act_ratio"] = act_ratio
    out["vol_median"] = vol_median
    out["prior_lowest_low"] = prior_lowest_low
    out["sma_exit"] = sma_exit
    out["close_below_sma"] = (close < sma_exit).astype(int)

    return out


def generate_signals(df, breakout_n, act_lookback, act_mult, exit_n):
    ind = indicators(df, breakout_n, act_lookback, act_mult, exit_n)
    close = df["close"]

    breakout_cond = close > ind["prior_highest_high"]
    activity_cond = ind["act_ratio"] > act_mult
    entries = (breakout_cond & activity_cond).fillna(False)

    exit_channel_cond = close < ind["prior_lowest_low"]

    below_sma = ind["close_below_sma"].fillna(0).astype(bool)
    two_consecutive_below_sma = below_sma & below_sma.shift(1).fillna(False)

    exits = (exit_channel_cond.fillna(False) | two_consecutive_below_sma)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits