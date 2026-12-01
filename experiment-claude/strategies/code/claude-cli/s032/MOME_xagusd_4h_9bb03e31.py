import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mom_period": (20, 250, "int"),
    "ma_period": (20, 250, "int"),
    "pullback_period": (10, 100, "int"),
    "atr_period": (5, 30, "int"),
    "atr_mult": (0.5, 4.0, "float"),
}


def indicators(df, mom_period, ma_period, pullback_period, atr_period, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno acumulado de las últimas mom_period barras (horizonte de varias semanas)
    cum_return = close / close.shift(mom_period) - 1.0

    # Media móvil de referencia de la misma escala temporal
    ma = close.rolling(window=ma_period, min_periods=ma_period).mean()

    # Máximo de las últimas pullback_period barras (para medir el retroceso)
    rolling_max = high.rolling(window=pullback_period, min_periods=pullback_period).max()

    # ATR clásico (rango verdadero suavizado)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    pullback_depth = rolling_max - close
    pullback_threshold = atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["cum_return"] = cum_return
    out["ma"] = ma
    out["rolling_max"] = rolling_max
    out["atr"] = atr
    out["pullback_depth"] = pullback_depth
    out["pullback_threshold"] = pullback_threshold
    return out


def generate_signals(df, mom_period, ma_period, pullback_period, atr_period, atr_mult):
    ind = indicators(df, mom_period, ma_period, pullback_period, atr_period, atr_mult)
    close = df["close"]

    # Tendencia alcista de fondo: retorno acumulado positivo y precio sobre su media
    trend_up = ind["cum_return"] > 0
    above_ma = close > ind["ma"]

    # Retroceso controlado: caída desde el máximo reciente de al menos atr_mult * ATR,
    # pero sin haber roto la media (se exige junto con above_ma)
    pulled_back = ind["pullback_depth"] >= ind["pullback_threshold"]

    entries = (trend_up & above_ma & pulled_back).fillna(False)

    # Salida si el precio pierde la media de referencia o el momentum se vuelve negativo
    exits = ((close < ind["ma"]) | (ind["cum_return"] < 0)).fillna(False)

    return entries, exits