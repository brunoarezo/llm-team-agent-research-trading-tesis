import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_tendencia": (30, 120, "int"),
    "ventana_entrada": (10, 60, "int"),
    "ventana_pendiente": (5, 40, "int"),
    "ventana_salida": (3, 30, "int"),
}


def indicators(df, ventana_tendencia, ventana_entrada, ventana_pendiente, ventana_salida):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(ventana_tendencia, min_periods=ventana_tendencia).mean()
    sma_tendencia_prev = sma_tendencia.shift(ventana_pendiente)
    pendiente = sma_tendencia - sma_tendencia_prev

    # Máximo de Donchian para la ruptura de entrada, calculado SOLO con barras
    # previas (shift(1)) para no incluir la barra actual en su propio umbral.
    donchian_alto_entrada = high.rolling(ventana_entrada, min_periods=ventana_entrada).max().shift(1)

    # Mínimo de Donchian corto para el trailing de salida, también basado
    # exclusivamente en barras previas.
    donchian_bajo_salida = low.rolling(ventana_salida, min_periods=ventana_salida).min().shift(1)

    out = pd.DataFrame(
        {
            "sma_tendencia": sma_tendencia,
            "sma_tendencia_prev": sma_tendencia_prev,
            "pendiente": pendiente,
            "donchian_alto_entrada": donchian_alto_entrada,
            "donchian_bajo_salida": donchian_bajo_salida,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ventana_tendencia, ventana_entrada, ventana_pendiente, ventana_salida):
    close = df["close"]

    ind = indicators(df, ventana_tendencia, ventana_entrada, ventana_pendiente, ventana_salida)

    filtro_regimen = ind["pendiente"] > 0
    sobre_tendencia = close > ind["sma_tendencia"]
    ruptura_alcista = close > ind["donchian_alto_entrada"]

    entradas = filtro_regimen & sobre_tendencia & ruptura_alcista
    entradas = entradas.fillna(False)

    ruptura_bajista = close < ind["donchian_bajo_salida"]
    salidas = ruptura_bajista.fillna(False)

    return entradas, salidas