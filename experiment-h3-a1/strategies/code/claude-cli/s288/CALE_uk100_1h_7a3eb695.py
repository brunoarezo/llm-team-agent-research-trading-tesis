import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "hora_entrada": (0, 23, "int"),
    "ultimas_n": (2, 10, "int"),
    "sma_n": (10, 60, "int"),
    "hold_bars": (6, 48, "int"),
}


def indicators(df, dia_entrada, hora_entrada, ultimas_n, sma_n, hold_bars):
    close = df["close"]

    ret_prev = close.pct_change(ultimas_n)
    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_prev"] = ret_prev
    out["sma"] = sma
    out["close_over_sma"] = close - sma
    out["dow"] = df.index.dayofweek
    out["hour"] = df.index.hour
    return out


def generate_signals(df, dia_entrada, hora_entrada, ultimas_n, sma_n, hold_bars):
    close = df["close"]

    ret_prev = close.pct_change(ultimas_n)
    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_slot = (dow == dia_entrada) & (hour == hora_entrada)
    cesion_previa = ret_prev < 0
    sobre_sma = close > sma

    entries = is_slot & cesion_previa & sobre_sma
    entries = entries.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.values]
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]

    exits = pd.Series(False, index=df.index)
    if len(exit_positions) > 0:
        exits.iloc[exit_positions] = True

    return entries, exits