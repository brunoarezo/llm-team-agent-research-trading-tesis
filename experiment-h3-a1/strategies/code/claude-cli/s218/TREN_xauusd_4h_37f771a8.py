import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_entrada": (60, 120, "int"),
    "n_tendencia": (30, 150, "int"),
    "n_salida": (20, 40, "int"),
}


def indicators(df, n_entrada, n_tendencia, n_salida):
    close = df["close"]

    # Canal de Donchian de cierres para la entrada (excluye la barra actual)
    donchian_high_entrada = close.shift(1).rolling(window=n_entrada, min_periods=n_entrada).max()

    # Media móvil simple de tendencia (excluye la barra actual)
    sma_tendencia = close.shift(1).rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    # Canal de Donchian de cierres para la salida (excluye la barra actual)
    donchian_low_salida = close.shift(1).rolling(window=n_salida, min_periods=n_salida).min()

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["donchian_high_entrada"] = donchian_high_entrada
    out["sma_tendencia"] = sma_tendencia
    out["donchian_low_salida"] = donchian_low_salida
    out["dist_a_ruptura"] = close - donchian_high_entrada
    out["dist_a_tendencia"] = close - sma_tendencia
    out["dist_a_salida"] = close - donchian_low_salida

    return out


def generate_signals(df, n_entrada, n_tendencia, n_salida):
    ind = indicators(df, n_entrada, n_tendencia, n_salida)

    close = df["close"]

    ruptura_alcista = close > ind["donchian_high_entrada"]
    sobre_tendencia = close > ind["sma_tendencia"]

    entries = (ruptura_alcista & sobre_tendencia).fillna(False)

    ruptura_bajista = close < ind["donchian_low_salida"]

    exits = ruptura_bajista.fillna(False)

    return entries, exits