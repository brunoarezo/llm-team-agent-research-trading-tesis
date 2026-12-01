import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "ventana_filtro": (10, 100, "int"),
    "hold_bars": (18, 40, "int"),
}


def indicators(df, hora_entrada, ventana_filtro, hold_bars):
    sma = df["close"].rolling(window=ventana_filtro, min_periods=ventana_filtro).mean()
    es_lunes = (df.index.dayofweek == 0)
    es_hora_entrada = (df.index.hour == hora_entrada)
    por_encima_sma = df["close"] > sma

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["es_lunes"] = es_lunes.astype(int)
    out["es_hora_entrada"] = es_hora_entrada.astype(int)
    out["por_encima_sma"] = por_encima_sma.astype(float)
    return out


def generate_signals(df, hora_entrada, ventana_filtro, hold_bars):
    sma = df["close"].rolling(window=ventana_filtro, min_periods=ventana_filtro).mean()

    es_lunes = (df.index.dayofweek == 0)
    es_hora_entrada = (df.index.hour == hora_entrada)
    filtro_tendencia = df["close"] > sma

    entries = pd.Series(es_lunes & es_hora_entrada & filtro_tendencia, index=df.index).fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = np.zeros(n, dtype=bool)
    exit_idx = entry_idx + hold_bars
    exit_idx = exit_idx[exit_idx < n]
    exits[exit_idx] = True
    exits = pd.Series(exits, index=df.index)

    return entries, exits