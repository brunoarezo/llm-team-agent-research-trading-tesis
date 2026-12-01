import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_larga": (100, 300, "int"),
    "n_media": (20, 80, "int"),
    "n_objetivo": (10, 60, "int"),
}


def indicators(df, n_larga, n_media, n_objetivo):
    sma_larga = df["close"].rolling(window=n_larga, min_periods=n_larga).mean()
    sma_media = df["close"].rolling(window=n_media, min_periods=n_media).mean()
    max_objetivo = (
        df["close"]
        .rolling(window=n_objetivo, min_periods=n_objetivo)
        .max()
        .shift(1)
    )

    return pd.DataFrame(
        {
            "sma_larga": sma_larga,
            "sma_media": sma_media,
            "max_objetivo": max_objetivo,
        },
        index=df.index,
    )


def generate_signals(df, n_larga, n_media, n_objetivo):
    ind = indicators(df, n_larga, n_media, n_objetivo)
    sma_larga = ind["sma_larga"]
    sma_media = ind["sma_media"]
    max_objetivo = ind["max_objetivo"]

    tendencia_alcista = df["close"] > sma_larga
    retroceso_a_media = df["low"] <= sma_media
    cierre_recupera_media = df["close"] > sma_media

    entries = tendencia_alcista & retroceso_a_media & cierre_recupera_media

    rotura_tendencia = df["close"] < sma_larga
    recuperacion_maximo = df["close"] > max_objetivo

    exits = rotura_tendencia | recuperacion_maximo

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits