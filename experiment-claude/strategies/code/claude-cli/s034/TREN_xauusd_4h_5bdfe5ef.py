import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "n_tend": (20, 100, "int"),
    "n_salida": (5, 30, "int"),
}


def indicators(df, n_canal, n_tend, n_salida):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de ruptura de entrada: máximo de las n_canal barras anteriores,
    # excluyendo la barra en curso (shift(1) antes de la ventana móvil).
    donchian_high = high.shift(1).rolling(window=n_canal, min_periods=n_canal).max()

    # Canal de salida: mínimo de las n_salida barras anteriores,
    # excluyendo la barra en curso.
    donchian_low_exit = low.shift(1).rolling(window=n_salida, min_periods=n_salida).min()

    # Media móvil larga de tendencia, calculada con cierres ya cerrados.
    sma_tend = close.rolling(window=n_tend, min_periods=n_tend).mean()

    # Referencia de pendiente: la misma media, n_tend/2 barras atrás.
    lag = max(1, n_tend // 2)
    sma_tend_ref = sma_tend.shift(lag)

    pendiente = sma_tend - sma_tend_ref

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "donchian_low_exit": donchian_low_exit,
            "sma_tend": sma_tend,
            "sma_tend_ref": sma_tend_ref,
            "pendiente": pendiente,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_canal, n_tend, n_salida):
    ind = indicators(df, n_canal, n_tend, n_salida)
    close = df["close"]

    ruptura_alcista = close > ind["donchian_high"]
    pendiente_positiva = ind["pendiente"] > 0

    entries = (ruptura_alcista & pendiente_positiva).fillna(False)

    ruptura_bajista = close < ind["donchian_low_exit"]
    bajo_media = close < ind["sma_tend"]

    exits = (ruptura_bajista | bajo_media).fillna(False)

    return entries, exits