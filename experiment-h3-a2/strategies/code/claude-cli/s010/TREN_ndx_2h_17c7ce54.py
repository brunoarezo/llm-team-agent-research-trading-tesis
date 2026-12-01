import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (60, 200, "int"),
    "entry_level": (0.55, 0.85, "float"),
    "exit_level": (0.20, 0.50, "float"),
    "sma_period": (150, 350, "int"),
}


def indicators(df, lookback, entry_level, exit_level, sma_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    roll_max = high.rolling(window=lookback, min_periods=lookback).max()
    roll_min = low.rolling(window=lookback, min_periods=lookback).min()
    rango = (roll_max - roll_min).replace(0, np.nan)

    pos = (close - roll_min) / rango

    sma = close.rolling(window=sma_period, min_periods=sma_period).mean()

    out = pd.DataFrame(index=df.index)
    out["pos"] = pos
    out["roll_max"] = roll_max
    out["roll_min"] = roll_min
    out["sma"] = sma
    out["close_above_sma"] = close > sma
    return out


def generate_signals(df, lookback, entry_level, exit_level, sma_period):
    ind = indicators(df, lookback, entry_level, exit_level, sma_period)
    pos = ind["pos"]
    sma = ind["sma"]
    close = df["close"]

    pos_prev = pos.shift(1)

    cruce_alza = (pos_prev < entry_level) & (pos >= entry_level)
    cruce_baja = (pos_prev >= exit_level) & (pos < exit_level)

    tendencia_alcista = close > sma
    tendencia_bajista = close < sma

    entries = cruce_alza & tendencia_alcista
    exits = cruce_baja | tendencia_bajista

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits