import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_corta": (5, 30, "int"),
    "ma_larga": (20, 100, "int"),
    "mult_vol": (1.0, 3.0, "float"),
    "ventana_vol": (10, 60, "int"),
    "canal_salida": (10, 60, "int"),
}


def indicators(df, ma_corta, ma_larga, mult_vol, ventana_vol, canal_salida):
    close = df["close"]
    volume = df["volume"]

    sma_corta = close.rolling(window=ma_corta, min_periods=ma_corta).mean()
    sma_larga = close.rolling(window=ma_larga, min_periods=ma_larga).mean()

    vol_media = volume.rolling(window=ventana_vol, min_periods=ventana_vol).mean()
    vol_ratio = volume / vol_media

    canal_min_salida = low_rolling_min(df["low"], canal_salida)

    diff = sma_corta - sma_larga

    out = pd.DataFrame(index=df.index)
    out["sma_corta"] = sma_corta
    out["sma_larga"] = sma_larga
    out["diff_medias"] = diff
    out["volumen"] = volume
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["canal_min_salida"] = canal_min_salida
    return out


def low_rolling_min(low, ventana):
    # mínimo de las `ventana` barras ANTERIORES (excluye la actual), sin usar info futura
    return low.shift(1).rolling(window=ventana, min_periods=ventana).min()


def generate_signals(df, ma_corta, ma_larga, mult_vol, ventana_vol, canal_salida):
    ind = indicators(df, ma_corta, ma_larga, mult_vol, ventana_vol, canal_salida)

    sma_corta = ind["sma_corta"]
    sma_larga = ind["sma_larga"]
    vol_ratio = ind["vol_ratio"]
    canal_min_salida = ind["canal_min_salida"]
    close = df["close"]

    cruce_arriba = (sma_corta > sma_larga) & (sma_corta.shift(1) <= sma_larga.shift(1))
    cruce_abajo = (sma_corta < sma_larga) & (sma_corta.shift(1) >= sma_larga.shift(1))

    confirmacion_volumen = vol_ratio > mult_vol

    entries = cruce_arriba & confirmacion_volumen

    salida_cruce = cruce_abajo
    salida_canal = close < canal_min_salida

    exits = salida_cruce | salida_canal

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits