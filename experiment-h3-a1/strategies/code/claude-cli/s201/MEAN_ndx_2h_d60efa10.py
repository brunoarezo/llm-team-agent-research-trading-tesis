import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vr_n": (5, 30, "int"),
    "contraccion_umbral": (0.3, 0.9, "float"),
    "pos_umbral": (0.1, 0.45, "float"),
    "tend_n": (20, 100, "int"),
    "hold_max": (2, 15, "int"),
}


def indicators(df, vr_n, contraccion_umbral, pos_umbral, tend_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rango = (high - low).replace(0, np.nan)
    posicion_cierre = (close - low) / rango

    retornos = close.pct_change()

    vr_c = retornos.rolling(vr_n).std()
    vr_l = retornos.rolling(vr_n * 4).std()
    ratio_vr = vr_c / vr_l.replace(0, np.nan)

    media_tend = close.rolling(tend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["posicion_cierre"] = posicion_cierre
    out["retornos"] = retornos
    out["vr_c"] = vr_c
    out["vr_l"] = vr_l
    out["ratio_vr"] = ratio_vr
    out["media_tend"] = media_tend
    return out


def generate_signals(df, vr_n, contraccion_umbral, pos_umbral, tend_n, hold_max):
    ind = indicators(df, vr_n, contraccion_umbral, pos_umbral, tend_n, hold_max)

    cond_entrada = (
        (ind["posicion_cierre"] < pos_umbral)
        & (ind["ratio_vr"] < contraccion_umbral)
        & (df["close"] > ind["media_tend"])
    ).fillna(False)

    n = len(df)
    high_vals = df["high"].to_numpy()
    close_vals = df["close"].to_numpy()
    cond_vals = cond_entrada.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    high_senal = np.nan
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if close_vals[i] > high_senal or barras_en_posicion >= hold_max:
                exits[i] = True
                en_posicion = False
                high_senal = np.nan
                barras_en_posicion = 0
        else:
            if cond_vals[i]:
                entries[i] = True
                en_posicion = True
                high_senal = high_vals[i]
                barras_en_posicion = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s