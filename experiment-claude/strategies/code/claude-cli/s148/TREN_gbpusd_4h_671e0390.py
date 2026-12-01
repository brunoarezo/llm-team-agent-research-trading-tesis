import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapida": (10, 60, "int"),
    "n_lenta": (50, 150, "int"),
    "n_rsi": (5, 25, "int"),
    "rsi_umbral": (20.0, 45.0, "float"),
    "rsi_salida": (45.0, 70.0, "float"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, n_rapida, n_lenta, n_rsi, rsi_umbral, rsi_salida):
    close = df["close"]

    sma_rapida = close.rolling(n_rapida, min_periods=n_rapida).mean()
    sma_lenta = close.rolling(n_lenta, min_periods=n_lenta).mean()
    rsi = _rsi(close, n_rsi)

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["rsi"] = rsi
    out["tendencia_alcista"] = sma_rapida > sma_lenta
    out["umbral_entrada"] = rsi_umbral
    out["umbral_salida"] = rsi_salida
    return out


def generate_signals(df, n_rapida, n_lenta, n_rsi, rsi_umbral, rsi_salida):
    ind = indicators(df, n_rapida, n_lenta, n_rsi, rsi_umbral, rsi_salida)

    tendencia_alcista = ind["tendencia_alcista"]
    rsi = ind["rsi"]
    sma_lenta = ind["sma_lenta"]
    close = df["close"]

    entries = tendencia_alcista & (rsi < rsi_umbral)
    exits = (rsi > rsi_salida) | (close < sma_lenta)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits