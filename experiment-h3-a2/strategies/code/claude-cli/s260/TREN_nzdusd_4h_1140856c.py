import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (40, 150, "int"),
    "n_salida": (10, 60, "int"),
    "n_lento": (30, 120, "int"),
    "vol_mult": (1.05, 2.5, "float"),
}


def indicators(df, n_canal, n_salida, n_lento, vol_mult):
    close = df["close"]
    volume = df["volume"]

    canal_alto = close.shift(1).rolling(n_canal).max()
    canal_bajo_salida = close.shift(1).rolling(n_salida).min()
    ma_lenta = close.rolling(n_lento).mean()

    vol_media_corta = volume.rolling(5).mean()
    vol_media_larga = volume.rolling(100).mean()
    vol_ratio = vol_media_corta / vol_media_larga

    out = pd.DataFrame(index=df.index)
    out["canal_alto"] = canal_alto
    out["canal_bajo_salida"] = canal_bajo_salida
    out["ma_lenta"] = ma_lenta
    out["vol_media_corta"] = vol_media_corta
    out["vol_media_larga"] = vol_media_larga
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, n_canal, n_salida, n_lento, vol_mult):
    close = df["close"]
    ind = indicators(df, n_canal, n_salida, n_lento, vol_mult)

    ruptura_alcista = close > ind["canal_alto"]
    participacion_ok = ind["vol_ratio"] > vol_mult
    sobre_tendencia = close > ind["ma_lenta"]

    entries = ruptura_alcista & participacion_ok & sobre_tendencia
    entries = entries.fillna(False)

    ruptura_bajista_salida = close < ind["canal_bajo_salida"]
    cruce_bajista_lento = (close < ind["ma_lenta"]) & (close.shift(1) >= ind["ma_lenta"].shift(1))

    exits = ruptura_bajista_salida | cruce_bajista_lento
    exits = exits.fillna(False)

    return entries, exits