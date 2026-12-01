import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_deriva": (60, 600, "int"),
    "ventana_pullback": (5, 60, "int"),
    "hold_max": (6, 96, "int"),
}


def indicators(df, ventana_deriva, ventana_pullback, hold_max):
    close = df["close"]
    low = df["low"]

    deriva = close / close.shift(ventana_deriva) - 1
    ma_pullback = close.rolling(ventana_pullback).mean()
    min_prev = low.shift(1).rolling(ventana_deriva).min()

    out = pd.DataFrame(index=df.index)
    out["deriva"] = deriva
    out["ma_pullback"] = ma_pullback
    out["min_prev"] = min_prev
    out["pullback_dentro_deriva"] = close < ma_pullback
    out["sin_ruptura"] = low >= min_prev
    return out


def generate_signals(df, ventana_deriva, ventana_pullback, hold_max):
    close = df["close"]
    low = df["low"]

    deriva = close / close.shift(ventana_deriva) - 1
    ma_pullback = close.rolling(ventana_pullback).mean()
    min_prev = low.shift(1).rolling(ventana_deriva).min()

    deriva_positiva = deriva > 0
    en_retroceso = close < ma_pullback
    sin_ruptura = low >= min_prev

    entries = deriva_positiva & en_retroceso & sin_ruptura
    entries = entries.fillna(False)

    vuelta_sobre_media = close > ma_pullback
    vuelta_sobre_media = vuelta_sobre_media.fillna(False)

    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    entries_arr = entries.to_numpy()
    vuelta_arr = vuelta_sobre_media.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            if vuelta_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entries_arr[i]:
                en_posicion = True
                barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits