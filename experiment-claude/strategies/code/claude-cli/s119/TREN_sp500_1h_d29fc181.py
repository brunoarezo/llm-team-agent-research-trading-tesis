import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (100, 300, "int"),
    "n_rsi": (7, 25, "int"),
    "rsi_umbral": (25.0, 45.0, "float"),
    "rsi_salida": (50.0, 70.0, "float"),
}


def _rsi(close, n_rsi):
    delta = close.diff()
    ganancia = delta.clip(lower=0.0)
    perdida = (-delta).clip(lower=0.0)
    avg_gain = ganancia.ewm(alpha=1.0 / n_rsi, min_periods=n_rsi, adjust=False).mean()
    avg_loss = perdida.ewm(alpha=1.0 / n_rsi, min_periods=n_rsi, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, n_tendencia, n_rsi, rsi_umbral, rsi_salida):
    close = df["close"]
    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    rsi = _rsi(close, n_rsi)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["rsi"] = rsi
    out["tendencia_alcista"] = close > sma_tendencia
    out["rsi_umbral"] = rsi_umbral
    out["rsi_salida"] = rsi_salida
    return out


def generate_signals(df, n_tendencia, n_rsi, rsi_umbral, rsi_salida):
    close = df["close"]
    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    rsi = _rsi(close, n_rsi)

    tendencia_alcista = close > sma_tendencia

    rsi_prev = rsi.shift(1)
    cruce_bajista_umbral = (rsi < rsi_umbral) & (rsi_prev >= rsi_umbral)

    entries = (cruce_bajista_umbral & tendencia_alcista).fillna(False)

    salida_rsi = rsi > rsi_salida
    salida_tendencia = ~tendencia_alcista
    exits = (salida_rsi | salida_tendencia).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits