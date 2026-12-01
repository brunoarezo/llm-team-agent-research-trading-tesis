import pandas as pd
import numpy as np

PARAM_SPACE = {
    "day_bars": (4, 40, "int"),
    "buffer_mult": (0.05, 1.0, "float"),
    "atr_window": (8, 60, "int"),
    "exit_lookback": (2, 15, "int"),
}


def indicators(df, day_bars, buffer_mult, atr_window, exit_lookback):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    # Extremos de las últimas day_bars barras CERRADAS (excluye la barra actual)
    prior_high = high.shift(1).rolling(day_bars, min_periods=day_bars).max()
    prior_low = low.shift(1).rolling(day_bars, min_periods=day_bars).min()

    entry_level = prior_high + buffer_mult * atr

    exit_level_day = low.shift(1).rolling(day_bars, min_periods=day_bars).min()
    exit_level_fast = low.shift(1).rolling(exit_lookback, min_periods=exit_lookback).min()
    exit_level = pd.concat([exit_level_day, exit_level_fast], axis=1).max(axis=1)

    out = pd.DataFrame(
        {
            "atr": atr,
            "prior_high": prior_high,
            "prior_low": prior_low,
            "entry_level": entry_level,
            "exit_level": exit_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, day_bars, buffer_mult, atr_window, exit_lookback):
    ind = indicators(df, day_bars, buffer_mult, atr_window, exit_lookback)
    close = df["close"]

    entries = close > ind["entry_level"]
    exits = close < ind["exit_level"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits