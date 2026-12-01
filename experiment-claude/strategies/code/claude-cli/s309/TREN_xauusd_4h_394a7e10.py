import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "don_n": (10, 40, "int"),
    "vol_n": (10, 50, "int"),
    "vol_corto": (2, 10, "int"),
    "vol_ratio": (0.5, 1.0, "float"),
}


def indicators(df, don_n, vol_n, vol_corto, vol_ratio):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Máximo/mínimo de las últimas don_n barras CERRADAS (excluye la actual)
    donchian_high = high.rolling(don_n).max().shift(1)
    donchian_low = low.rolling(don_n).min().shift(1)

    # Media de volumen de tics de vol_n barras (excluye la actual)
    vol_media = volume.rolling(vol_n).mean().shift(1)

    # Media corta de participación reciente (incluye la barra actual)
    vol_media_corta = volume.rolling(vol_corto).mean()

    ratio_participacion = vol_media_corta / vol_media

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["vol_media"] = vol_media
    out["vol_media_corta"] = vol_media_corta
    out["ratio_participacion"] = ratio_participacion
    out["umbral_ratio"] = vol_ratio
    return out


def generate_signals(df, don_n, vol_n, vol_corto, vol_ratio):
    ind = indicators(df, don_n, vol_n, vol_corto, vol_ratio)

    volume = df["volume"]
    close = df["close"]

    # Volumen de la propia barra de ruptura debe superar su media histórica
    vol_actual_ok = volume > ind["vol_media"]

    ruptura = close > ind["donchian_high"]
    entries = ruptura & vol_actual_ok

    agotamiento = ind["ratio_participacion"] < ind["umbral_ratio"]
    perdida_estructura = close < ind["donchian_low"]

    exits = agotamiento | perdida_estructura

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits