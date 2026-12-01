import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "banda_n": (10, 60, "int"),
    "k_desv": (1.0, 3.5, "float"),
    "vol_ratio": (0.3, 1.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, banda_n, k_desv, vol_ratio, hold_max):
    media = df["close"].rolling(banda_n, min_periods=banda_n).mean()
    desviacion = df["close"].rolling(banda_n, min_periods=banda_n).std()
    banda_inferior = media - k_desv * desviacion

    vol_media = df["volume"].rolling(100, min_periods=100).mean()
    vol_rel = df["volume"] / vol_media

    ret_3b = df["close"].pct_change(3)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desviacion"] = desviacion
    out["banda_inferior"] = banda_inferior
    out["vol_media"] = vol_media
    out["vol_rel"] = vol_rel
    out["ret_3b"] = ret_3b
    return out


def generate_signals(df, banda_n, k_desv, vol_ratio, hold_max):
    ind = indicators(df, banda_n, k_desv, vol_ratio, hold_max)

    cond_precio = df["close"] < ind["banda_inferior"]
    cond_volumen = ind["vol_rel"] < vol_ratio
    cond_momentum = ind["ret_3b"] < 0

    entries = (cond_precio & cond_volumen & cond_momentum).fillna(False)

    vuelve_media = df["close"] > ind["media"]
    vuelve_media = vuelve_media.fillna(False)

    entries_vals = entries.to_numpy()
    vuelve_vals = vuelve_media.to_numpy()
    n = len(df)
    exits_vals = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_pos = 0

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if vuelve_vals[i] or barras_en_pos >= hold_max:
                exits_vals[i] = True
                en_posicion = False
                barras_en_pos = 0
        if not en_posicion and entries_vals[i]:
            en_posicion = True
            barras_en_pos = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits