import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_canal": (10, 60, "int"),
    "mult_tics": (1.0, 3.0, "float"),
    "ventana_tendencia": (20, 150, "int"),
    "trail_barras": (5, 40, "int"),
}


def indicators(df, ventana_canal, mult_tics, ventana_tendencia, trail_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    canal_max_prev = high.rolling(ventana_canal).max().shift(1)
    canal_min_prev = low.rolling(ventana_canal).min().shift(1)

    vol_media_prev = volume.rolling(ventana_canal).mean().shift(1)
    vol_ratio = volume / vol_media_prev

    media_tendencia = close.rolling(ventana_tendencia).mean()

    trail_min_prev = low.rolling(trail_barras).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["canal_max_prev"] = canal_max_prev
    out["canal_min_prev"] = canal_min_prev
    out["vol_media_prev"] = vol_media_prev
    out["vol_ratio"] = vol_ratio
    out["media_tendencia"] = media_tendencia
    out["trail_min_prev"] = trail_min_prev
    out["mult_tics"] = mult_tics
    return out


def generate_signals(df, ventana_canal, mult_tics, ventana_tendencia, trail_barras):
    ind = indicators(df, ventana_canal, mult_tics, ventana_tendencia, trail_barras)
    close = df["close"]

    ruptura = close > ind["canal_max_prev"]
    participacion = ind["vol_ratio"] > mult_tics
    tendencia_ok = close > ind["media_tendencia"]

    entries = (ruptura & participacion & tendencia_ok).fillna(False)

    exits = (close < ind["trail_min_prev"]).fillna(False)

    return entries, exits