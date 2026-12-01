import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dias_rango": (5, 30, "int"),
    "lookback_momentum": (10, 60, "int"),
    "ventana_volumen": (10, 40, "int"),
}


def indicators(df, dias_rango, lookback_momentum, ventana_volumen):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Rango de las ultimas D sesiones COMPLETAS: se excluye la barra actual
    # desplazando una posicion antes de calcular el rolling, para no usar
    # el propio high/low de la barra en curso como parte de su propio rango.
    rango_max = high.shift(1).rolling(window=dias_rango, min_periods=dias_rango).max()
    rango_min = low.shift(1).rolling(window=dias_rango, min_periods=dias_rango).min()

    # Momentum de plazo largo: cierre actual vs cierre de hace L barras.
    close_lag = close.shift(lookback_momentum)
    momentum = close - close_lag

    # Mediana de volumen de las ultimas N barras (sin incluir la barra actual)
    # para filtrar rupturas en sesiones de baja actividad (ej. asiatica).
    volumen_mediana = volume.shift(1).rolling(window=ventana_volumen, min_periods=ventana_volumen).median()

    out = pd.DataFrame(index=df.index)
    out["rango_max"] = rango_max
    out["rango_min"] = rango_min
    out["momentum"] = momentum
    out["close_lag"] = close_lag
    out["volumen_mediana"] = volumen_mediana
    out["volume"] = volume
    return out


def generate_signals(df, dias_rango, lookback_momentum, ventana_volumen):
    ind = indicators(df, dias_rango, lookback_momentum, ventana_volumen)
    close = df["close"]

    ruptura_alcista = close > ind["rango_max"]
    momentum_alcista = close > ind["close_lag"]
    volumen_confirmado = ind["volume"] > ind["volumen_mediana"]

    entries = ruptura_alcista & momentum_alcista & volumen_confirmado

    ruptura_bajista = close < ind["rango_min"]
    momentum_bajista = close < ind["close_lag"]

    exits = ruptura_bajista | momentum_bajista

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits