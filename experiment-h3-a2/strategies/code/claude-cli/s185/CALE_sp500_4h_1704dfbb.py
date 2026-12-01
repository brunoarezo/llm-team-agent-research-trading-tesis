import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (13, 21, "int"),
    "hora_salida": (13, 21, "int"),
    "n_tendencia": (10, 60, "int"),
    "hold_max": (4, 20, "int"),
}


def indicators(df, hora_entrada, hora_salida, n_tendencia, hold_max):
    close = df["close"]

    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    retroceso_2b = close - close.shift(2)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    es_martes_entrada = (dow == 1) & (hour >= hora_entrada)
    es_jueves_salida = (dow == 3) & (hour >= hora_salida)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["retroceso_2b"] = retroceso_2b
    out["es_martes_entrada"] = es_martes_entrada.astype(int)
    out["es_jueves_salida"] = es_jueves_salida.astype(int)
    return out


def generate_signals(df, hora_entrada, hora_salida, n_tendencia, hold_max):
    close = df["close"]

    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    # Solo la primera barra del martes que cumple hora >= hora_entrada
    es_martes_hora = (dow == 1) & (hour >= hora_entrada)
    es_primera_martes = es_martes_hora & (~es_martes_hora.shift(1, fill_value=False))

    retroceso = close < close.shift(2)
    sobre_tendencia = close > sma_tendencia

    entries = es_primera_martes & retroceso & sobre_tendencia
    entries = entries.fillna(False)

    # Salida: primera barra del jueves con hora >= hora_salida
    es_jueves_hora = (dow == 3) & (hour >= hora_salida)
    es_primera_jueves = es_jueves_hora & (~es_jueves_hora.shift(1, fill_value=False))

    n = len(df)
    entries_arr = entries.to_numpy()
    salida_jueves_arr = es_primera_jueves.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_pos = 0
    idx_entrada = -1

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            debe_salir_jueves = salida_jueves_arr[i] and i > idx_entrada
            debe_salir_hold = barras_en_pos >= hold_max
            if debe_salir_jueves or debe_salir_hold:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
                idx_entrada = -1
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_pos = 0
            idx_entrada = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits