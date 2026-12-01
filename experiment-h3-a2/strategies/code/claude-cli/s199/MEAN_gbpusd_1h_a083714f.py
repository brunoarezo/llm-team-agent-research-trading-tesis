import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (10, 40, "int"),
    "k": (1.0, 3.5, "float"),
    "sma_larga": (50, 250, "int"),
    "hora_ini": (11, 15, "int"),
    "ventana_h": (3, 7, "int"),
}


def indicators(df, sma_n, k, sma_larga, hora_ini, ventana_h):
    close = df["close"]

    sma_media = close.rolling(sma_n).mean()
    sma_std = close.rolling(sma_n).std()
    banda_inferior = sma_media - k * sma_std

    sma_tendencia = close.rolling(sma_larga).mean()

    hora = df.index.hour
    hora_fin = (hora_ini + ventana_h) % 24
    if hora_ini <= hora_fin:
        en_ventana = (hora >= hora_ini) & (hora < hora_fin)
    else:
        en_ventana = (hora >= hora_ini) | (hora < hora_fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_media"] = sma_media
    out["sma_std"] = sma_std
    out["banda_inferior"] = banda_inferior
    out["sma_tendencia"] = sma_tendencia
    out["en_ventana"] = en_ventana.astype(float)
    out["distancia_banda"] = close - banda_inferior
    return out


def generate_signals(df, sma_n, k, sma_larga, hora_ini, ventana_h):
    close = df["close"]
    ind = indicators(df, sma_n, k, sma_larga, hora_ini, ventana_h)

    en_ventana = ind["en_ventana"] > 0.5

    entries = (
        (close < ind["banda_inferior"])
        & en_ventana
        & (close > ind["sma_tendencia"])
    ).fillna(False)

    exits = (close > ind["sma_media"]).fillna(False)

    entries = entries & entries.notna()
    exits = exits & exits.notna()

    return entries, exits