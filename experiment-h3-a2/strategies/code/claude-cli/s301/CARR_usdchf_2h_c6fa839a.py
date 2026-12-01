import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (50, 150, "int"),
    "n_pendiente": (5, 30, "int"),
    "n_rsi": (7, 21, "int"),
    "rsi_entrada": (35.0, 50.0, "float"),
    "rsi_salida": (55.0, 70.0, "float"),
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


def indicators(df, n_tendencia, n_pendiente, n_rsi, rsi_entrada, rsi_salida):
    close = df["close"]

    sma = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    sma_pendiente = sma - sma.shift(n_pendiente)
    rsi = _rsi(close, n_rsi)

    regimen_tendencia = (close > sma) & (sma_pendiente > 0.0)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_pendiente"] = sma_pendiente
    out["rsi"] = rsi
    out["regimen_tendencia"] = regimen_tendencia.astype(float)
    return out


def generate_signals(df, n_tendencia, n_pendiente, n_rsi, rsi_entrada, rsi_salida):
    close = df["close"]

    sma = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    sma_pendiente = sma - sma.shift(n_pendiente)
    rsi = _rsi(close, n_rsi)

    regimen_tendencia = (close > sma) & (sma_pendiente > 0.0)
    retroceso_superficial = (rsi < rsi_entrada) & (close > sma)

    condicion_entrada = regimen_tendencia & retroceso_superficial
    # Se abre en la barra siguiente a que se cumplan ambas condiciones sobre barras cerradas.
    entries = condicion_entrada.shift(1).fillna(False).astype(bool)

    recuperacion_rsi = rsi > rsi_salida
    fin_regimen = close < sma
    condicion_salida = recuperacion_rsi | fin_regimen
    exits = condicion_salida.shift(1).fillna(False).astype(bool)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits