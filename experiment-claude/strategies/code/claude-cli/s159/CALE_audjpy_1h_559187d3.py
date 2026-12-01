import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "sma_n": (20, 200, "int"),
    "hold_bars": (1, 24, "int"),
    "dia_min": (0, 4, "int"),
    "dia_max": (0, 4, "int"),
}


def indicators(df, hora_entrada, sma_n, hold_bars, dia_min, dia_max):
    sma = df["close"].rolling(window=sma_n, min_periods=sma_n).mean()
    hora = df.index.hour
    dia = df.index.dayofweek

    lo = min(dia_min, dia_max)
    hi = max(dia_min, dia_max)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["close_vs_sma"] = df["close"] - sma
    out["hora"] = hora
    out["dia_semana"] = dia
    out["es_hora_entrada"] = (hora == hora_entrada).astype(int)
    out["es_dia_valido"] = ((dia >= lo) & (dia <= hi)).astype(int)
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, hora_entrada, sma_n, hold_bars, dia_min, dia_max):
    ind = indicators(df, hora_entrada, sma_n, hold_bars, dia_min, dia_max)

    tendencia_alcista = df["close"] > ind["sma"]
    es_hora = ind["es_hora_entrada"] == 1
    es_dia = ind["es_dia_valido"] == 1

    sma_valida = ind["sma"].notna()

    entries = es_hora & es_dia & tendencia_alcista & sma_valida
    entries = entries.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.values]

    exits = np.zeros(n, dtype=bool)
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits[exit_positions] = True

    exits = pd.Series(exits, index=df.index)

    return entries, exits