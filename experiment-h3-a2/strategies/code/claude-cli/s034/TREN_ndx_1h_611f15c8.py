import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (20, 120, "int"),
    "n_tend": (50, 300, "int"),
    "n_pend": (5, 60, "int"),
    "n_salida": (5, 60, "int"),
}


def indicators(df, n_canal, n_tend, n_pend, n_salida):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian para la ruptura de entrada: maximo de las
    # ultimas n_canal barras EXCLUYENDO la barra actual.
    donchian_high_entrada = high.rolling(window=n_canal).max().shift(1)

    # Canal de Donchian para la ruptura de salida: minimo de las
    # ultimas n_salida barras EXCLUYENDO la barra actual.
    donchian_low_salida = low.rolling(window=n_salida).min().shift(1)

    # Media movil de tendencia larga, calculada solo con barras ya
    # cerradas (incluida la actual, que ya cerro).
    sma_tend = close.rolling(window=n_tend).mean()

    # Valor de esa misma media n_pend barras atras, para medir la
    # pendiente sin usar informacion futura.
    sma_tend_ref = sma_tend.shift(n_pend)

    pendiente = sma_tend - sma_tend_ref

    out = pd.DataFrame(
        {
            "donchian_high_entrada": donchian_high_entrada,
            "donchian_low_salida": donchian_low_salida,
            "sma_tend": sma_tend,
            "sma_tend_ref": sma_tend_ref,
            "pendiente": pendiente,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_canal, n_tend, n_pend, n_salida):
    ind = indicators(df, n_canal, n_tend, n_pend, n_salida)
    close = df["close"]

    ruptura_alcista = close > ind["donchian_high_entrada"]
    pendiente_positiva = ind["sma_tend"] > ind["sma_tend_ref"]

    entries = (ruptura_alcista & pendiente_positiva).fillna(False)

    ruptura_bajista = close < ind["donchian_low_salida"]
    pierde_tendencia = close < ind["sma_tend"]

    exits = (ruptura_bajista | pierde_tendencia).fillna(False)

    return entries, exits