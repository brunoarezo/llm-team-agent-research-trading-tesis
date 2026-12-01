import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "salida_n": (3, 30, "int"),
    "cierre_min": (0.5, 0.95, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df, donchian_n, salida_n, cierre_min, hold_max):
    eps = 1e-12

    canal_alto = df["high"].rolling(donchian_n).max().shift(1)
    canal_bajo_salida = df["low"].rolling(salida_n).min().shift(1)

    rango = df["high"] - df["low"]
    posicion_cierre = (df["close"] - df["low"]) / (rango + eps)

    ruptura = df["close"] > canal_alto
    cierre_fuerte = posicion_cierre > cierre_min

    out = pd.DataFrame(index=df.index)
    out["canal_alto"] = canal_alto
    out["canal_bajo_salida"] = canal_bajo_salida
    out["posicion_cierre"] = posicion_cierre
    out["ruptura"] = ruptura.astype(float)
    out["cierre_fuerte"] = cierre_fuerte.astype(float)

    return out


def generate_signals(df, donchian_n, salida_n, cierre_min, hold_max):
    eps = 1e-12

    canal_alto = df["high"].rolling(donchian_n).max().shift(1)
    canal_bajo_salida = df["low"].rolling(salida_n).min().shift(1)

    rango = df["high"] - df["low"]
    posicion_cierre = (df["close"] - df["low"]) / (rango + eps)

    entries_raw = (df["close"] > canal_alto) & (posicion_cierre > cierre_min)
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0
    canal_bajo_vals = canal_bajo_salida.to_numpy()
    close_vals = df["close"].to_numpy()
    entries_raw_vals = entries_raw.to_numpy()

    for i in range(n):
        if not en_posicion:
            if entries_raw_vals[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            cb = canal_bajo_vals[i]
            salida_por_canal = (not np.isnan(cb)) and (close_vals[i] < cb)
            salida_por_tiempo = barras_en_posicion >= hold_max
            if salida_por_canal or salida_por_tiempo:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits