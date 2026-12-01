import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_momentum": (10, 60, "int"),
    "ventana_persistencia": (5, 20, "int"),
    "umbral_persistencia": (0.5, 0.8, "float"),
    "ventana_salida": (3, 15, "int"),
}


def indicators(df, ventana_momentum, ventana_persistencia, umbral_persistencia, ventana_salida):
    close = df["close"]

    momentum = close / close.shift(ventana_momentum) - 1

    up_close = (close > close.shift(1)).astype(float)
    frac_persistencia = up_close.rolling(ventana_persistencia).mean()

    sma_momentum = close.rolling(ventana_momentum).mean()
    sma_salida = close.rolling(ventana_salida).mean()

    out = pd.DataFrame(
        {
            "momentum": momentum,
            "frac_persistencia": frac_persistencia,
            "sma_momentum": sma_momentum,
            "sma_salida": sma_salida,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ventana_momentum, ventana_persistencia, umbral_persistencia, ventana_salida):
    ind = indicators(
        df,
        ventana_momentum=ventana_momentum,
        ventana_persistencia=ventana_persistencia,
        umbral_persistencia=umbral_persistencia,
        ventana_salida=ventana_salida,
    )

    close = df["close"]

    momentum_positivo = ind["momentum"] > 0
    persistencia_suficiente = ind["frac_persistencia"] > umbral_persistencia
    sobre_sma_momentum = close > ind["sma_momentum"]

    entries = momentum_positivo & persistencia_suficiente & sobre_sma_momentum
    entries = entries.fillna(False)

    momentum_girado = ind["momentum"] <= 0
    bajo_sma_salida = close < ind["sma_salida"]

    exits = momentum_girado | bajo_sma_salida
    exits = exits.fillna(False)

    return entries, exits