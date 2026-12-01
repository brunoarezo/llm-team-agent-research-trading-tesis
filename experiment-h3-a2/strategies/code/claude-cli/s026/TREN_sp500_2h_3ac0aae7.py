import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapida": (5, 20, "int"),
    "n_lenta": (15, 60, "int"),
    "n_filtro": (50, 300, "int"),
}


def indicators(df, n_rapida, n_lenta, n_filtro):
    close = df["close"]

    media_rapida = close.rolling(window=n_rapida, min_periods=n_rapida).mean()
    media_lenta = close.rolling(window=n_lenta, min_periods=n_lenta).mean()
    media_filtro = close.rolling(window=n_filtro, min_periods=n_filtro).mean()

    diferencia_medias = media_rapida - media_lenta
    distancia_filtro = close - media_filtro

    return pd.DataFrame(
        {
            "media_rapida": media_rapida,
            "media_lenta": media_lenta,
            "media_filtro": media_filtro,
            "diferencia_medias": diferencia_medias,
            "distancia_filtro": distancia_filtro,
        },
        index=df.index,
    )


def generate_signals(df, n_rapida, n_lenta, n_filtro):
    ind = indicators(df, n_rapida, n_lenta, n_filtro)

    media_rapida = ind["media_rapida"]
    media_lenta = ind["media_lenta"]
    media_filtro = ind["media_filtro"]
    close = df["close"]

    cruce_arriba = (media_rapida > media_lenta) & (
        media_rapida.shift(1) <= media_lenta.shift(1)
    )
    cruce_abajo = (media_rapida < media_lenta) & (
        media_rapida.shift(1) >= media_lenta.shift(1)
    )

    filtro_tendencia = close > media_filtro

    entradas = cruce_arriba & filtro_tendencia
    salidas = cruce_abajo | (close < media_filtro)

    datos_validos = (
        media_rapida.notna() & media_lenta.notna() & media_filtro.notna()
    )
    entradas = entradas & datos_validos
    salidas = salidas & datos_validos

    entradas = entradas.fillna(False)
    salidas = salidas.fillna(False)

    return entradas, salidas