import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (50, 300, "int"),
    "n_corta": (5, 60, "int"),
    "n_pullback": (2, 20, "int"),
    "n_rsi": (5, 30, "int"),
    "rsi_umbral": (25.0, 55.0, "float"),
}


def indicators(df, n_tendencia, n_corta, n_pullback, n_rsi, rsi_umbral):
    close = df["close"]
    high = df["high"]

    # Tendencia de fondo
    sma_tendencia = close.rolling(n_tendencia).mean()
    # SMA corta usada como referencia de salida/pullback
    sma_corta = close.rolling(n_corta).mean()

    # RSI clásico (media simple de ganancias/pérdidas), sin usar barras futuras
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.rolling(n_rsi).mean()
    avg_loss = loss.rolling(n_rsi).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    # Mínimo del RSI en las n_pullback barras previas (excluye la barra actual)
    min_rsi_pullback = rsi.rolling(n_pullback).min().shift(1)

    # Máximo de las 2 barras previas (nivel de reanudación)
    resistencia_2 = pd.concat([high.shift(1), high.shift(2)], axis=1).max(axis=1)

    # Máximo de cierre en las n_pullback*3 barras previas (nivel de toma de beneficio)
    takeprofit_level = close.rolling(n_pullback * 3).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["sma_corta"] = sma_corta
    out["rsi"] = rsi
    out["min_rsi_pullback"] = min_rsi_pullback
    out["resistencia_2"] = resistencia_2
    out["takeprofit_level"] = takeprofit_level
    return out


def generate_signals(df, n_tendencia, n_corta, n_pullback, n_rsi, rsi_umbral):
    ind = indicators(df, n_tendencia, n_corta, n_pullback, n_rsi, rsi_umbral)
    close = df["close"]

    # --- Entrada ---
    tendencia_alcista = close > ind["sma_tendencia"]
    retroceso_somero = ind["min_rsi_pullback"] < rsi_umbral
    reanudacion_confirmada = close > ind["resistencia_2"]

    entries = (tendencia_alcista & retroceso_somero & reanudacion_confirmada).fillna(False)

    # --- Salida ---
    pierde_sma_corta = close < ind["sma_corta"]
    toma_beneficio_extension = close > ind["takeprofit_level"]
    pierde_tendencia_fondo = close < ind["sma_tendencia"]

    exits = (pierde_sma_corta | toma_beneficio_extension | pierde_tendencia_fondo).fillna(False)

    return entries, exits