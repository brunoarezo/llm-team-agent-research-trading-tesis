import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_larga": (100, 300, "int"),
    "n_corta": (10, 50, "int"),
    "n_rsi": (5, 30, "int"),
    "rsi_umbral": (25.0, 50.0, "float"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, n_larga, n_corta, n_rsi, rsi_umbral):
    close = df["close"]

    ma_larga = close.rolling(n_larga, min_periods=n_larga).mean()
    ma_corta = close.rolling(n_corta, min_periods=n_corta).mean()
    rsi = _rsi(close, n_rsi)

    estructura_intacta = close > ma_larga
    retroceso = close < ma_corta

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga
    out["ma_corta"] = ma_corta
    out["rsi"] = rsi
    out["estructura_intacta"] = estructura_intacta.astype(float)
    out["retroceso"] = retroceso.astype(float)
    return out


def generate_signals(df, n_larga, n_corta, n_rsi, rsi_umbral):
    close = df["close"]

    ma_larga = close.rolling(n_larga, min_periods=n_larga).mean()
    ma_corta = close.rolling(n_corta, min_periods=n_corta).mean()
    rsi = _rsi(close, n_rsi)

    estructura_intacta = close > ma_larga
    retroceso = close < ma_corta
    rsi_bajo = rsi < rsi_umbral

    entries = (estructura_intacta & retroceso & rsi_bajo).fillna(False)

    estructura_rota = close < ma_larga
    recupero = close > ma_corta
    exits = (recupero | estructura_rota).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits