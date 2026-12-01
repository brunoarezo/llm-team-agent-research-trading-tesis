import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mult_expansion": (1.2, 3.5, "float"),
    "lookback": (10, 80, "int"),
    "hold_max": (2, 15, "int"),
}


def indicators(df, mult_expansion, lookback, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango_norm = (high - low) / close

    atr_norm_media = rango_norm.rolling(window=lookback, min_periods=lookback).mean()

    expansion = rango_norm > (mult_expansion * atr_norm_media)

    rango_prev = rango_norm.shift(1)
    atr_prev_media = atr_norm_media.shift(1)
    expansion_prev = rango_prev > (mult_expansion * atr_prev_media)

    contraccion_confirmada = rango_norm < (rango_prev / 2.0)

    low_prev = low.shift(1)
    no_perforado = close > low_prev

    out = pd.DataFrame(index=df.index)
    out["rango_norm"] = rango_norm
    out["atr_norm_media"] = atr_norm_media
    out["expansion_prev"] = expansion_prev.astype(float)
    out["contraccion_confirmada"] = contraccion_confirmada.astype(float)
    out["no_perforado"] = no_perforado.astype(float)
    out["expansion"] = expansion.astype(float)

    return out


def generate_signals(df, mult_expansion, lookback, hold_max):
    ind = indicators(df, mult_expansion, lookback, hold_max)

    rango_norm = ind["rango_norm"]
    atr_norm_media = ind["atr_norm_media"]
    expansion_prev = ind["expansion_prev"] > 0.5
    contraccion_confirmada = ind["contraccion_confirmada"] > 0.5
    no_perforado = ind["no_perforado"] > 0.5

    entradas = expansion_prev & contraccion_confirmada & no_perforado
    entradas = entradas.fillna(False)

    vol_decayo = rango_norm < atr_norm_media
    vol_decayo = vol_decayo.fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = entradas.to_numpy()
    vol_decayo_arr = vol_decayo.to_numpy()
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if vol_decayo_arr[i] or barras_en_posicion >= hold_max:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if (not en_posicion) and entradas_arr[i] and not salidas_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas