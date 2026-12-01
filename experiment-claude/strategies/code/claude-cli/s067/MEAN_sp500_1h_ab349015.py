import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_larga": (50, 300, "int"),
    "n_low": (3, 30, "int"),
    "hold_max": (2, 24, "int"),
    "hora_inicio": (12, 16, "int"),
    "hora_fin": (19, 23, "int"),
}


def indicators(df, ma_larga, n_low, hold_max, hora_inicio, hora_fin):
    close = df["close"]
    low = df["low"]

    sma_larga = close.rolling(ma_larga).mean()

    # Mínimo y máximo de las últimas n_low barras, incluyendo la actual,
    # calculados solo con datos ya cerrados (sin look-ahead).
    min_n = low.rolling(n_low).min()
    max_n = df["high"].rolling(n_low).max()

    es_minimo_n = (low <= min_n)

    hora = pd.Series(df.index.hour, index=df.index)
    en_sesion = (hora >= hora_inicio) & (hora < hora_fin)

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["min_n_low"] = min_n
    out["max_n_low"] = max_n
    out["es_minimo_n"] = es_minimo_n.astype(float)
    out["en_sesion"] = en_sesion.astype(float)
    out["tendencia_alcista"] = (close > sma_larga).astype(float)

    return out


def generate_signals(df, ma_larga, n_low, hold_max, hora_inicio, hora_fin):
    close = df["close"]
    ind = indicators(df, ma_larga, n_low, hold_max, hora_inicio, hora_fin)

    sma_larga = ind["sma_larga"]
    max_n_low = ind["max_n_low"]
    tendencia_alcista = ind["tendencia_alcista"] > 0.5
    es_minimo_n = ind["es_minimo_n"] > 0.5
    en_sesion = ind["en_sesion"] > 0.5

    entries = tendencia_alcista & es_minimo_n & en_sesion & sma_larga.notna()

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma_larga.to_numpy()
    max_n_arr = max_n_low.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_pos = 0
    objetivo_max = np.nan

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            salida = False

            # Salida por recuperación: el cierre supera el máximo previo a la entrada
            if not np.isnan(objetivo_max) and close_arr[i] > objetivo_max:
                salida = True

            # Salida por tiempo máximo en posición
            if bars_in_pos >= hold_max:
                salida = True

            # Salida por ruptura de tendencia de fondo
            if not np.isnan(sma_arr[i]) and close_arr[i] < sma_arr[i]:
                salida = True

            if salida:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
                objetivo_max = np.nan
                continue

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            bars_in_pos = 0
            objetivo_max = max_n_arr[i]

    entries_final = pd.Series(entries_arr, index=df.index)
    exits_final = pd.Series(exits_arr, index=df.index)

    return entries_final, exits_final