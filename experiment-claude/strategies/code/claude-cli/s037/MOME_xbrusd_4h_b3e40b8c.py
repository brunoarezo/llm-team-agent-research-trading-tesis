import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "n_salida": (5, 40, "int"),
    "umbral_vol": (0.7, 1.8, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_rango, n_salida, umbral_vol, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    rango_max = high.rolling(n_rango).max().shift(1)
    canal_min_salida = low.rolling(n_salida).min().shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_media = atr.rolling(50).mean()
    atr_umbral = atr_media * umbral_vol

    out = pd.DataFrame(index=df.index)
    out["rango_max"] = rango_max
    out["canal_min_salida"] = canal_min_salida
    out["atr"] = atr
    out["atr_media_50"] = atr_media
    out["atr_umbral"] = atr_umbral
    return out


def generate_signals(df, n_rango, n_salida, umbral_vol, hold_max):
    ind = indicators(df, n_rango, n_salida, umbral_vol, hold_max)
    close = df["close"]

    ruptura = close > ind["rango_max"]
    filtro_vol = ind["atr"] > ind["atr_umbral"]

    entradas_raw = (ruptura & filtro_vol).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    canal_min = ind["canal_min_salida"]
    en_posicion = False
    barras_en_posicion = 0

    close_vals = close.values
    canal_min_vals = canal_min.values
    entradas_vals = entradas_raw.values

    for i in range(n):
        if not en_posicion:
            if entradas_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida_canal = (
                not np.isnan(canal_min_vals[i]) and close_vals[i] < canal_min_vals[i]
            )
            salida_tiempo = barras_en_posicion >= hold_max
            if salida_canal or salida_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits