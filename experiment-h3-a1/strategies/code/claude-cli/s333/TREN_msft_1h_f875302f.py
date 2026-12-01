import pandas as pd
import numpy as np

PARAM_SPACE = {
    "len_tendencia": (100, 300, "int"),
    "len_rsi": (4, 20, "int"),
    "umbral_rsi": (20.0, 40.0, "float"),
    "umbral_salida": (45.0, 70.0, "float"),
    "hold_max": (5, 30, "int"),
}


def _rsi(close, len_rsi):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / len_rsi, adjust=False, min_periods=len_rsi).mean()
    avg_loss = loss.ewm(alpha=1.0 / len_rsi, adjust=False, min_periods=len_rsi).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, len_tendencia, len_rsi, umbral_rsi, umbral_salida, hold_max):
    close = df["close"]
    sma_tendencia = close.rolling(window=len_tendencia, min_periods=len_tendencia).mean()
    rsi = _rsi(close, len_rsi)
    tendencia_alcista = (close > sma_tendencia).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["rsi"] = rsi
    out["tendencia_alcista"] = tendencia_alcista
    out["umbral_rsi"] = umbral_rsi
    out["umbral_salida"] = umbral_salida
    return out


def generate_signals(df, len_tendencia, len_rsi, umbral_rsi, umbral_salida, hold_max):
    close = df["close"]
    sma_tendencia = close.rolling(window=len_tendencia, min_periods=len_tendencia).mean()
    rsi = _rsi(close, len_rsi)

    en_tendencia = close > sma_tendencia
    retroceso = rsi < umbral_rsi

    entries = (en_tendencia & retroceso).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    rsi_vals = rsi.to_numpy()
    entries_vals = entries.to_numpy()
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            rsi_actual = rsi_vals[i]
            salida_por_rsi = (not np.isnan(rsi_actual)) and (rsi_actual > umbral_salida)
            salida_por_tiempo = barras_en_posicion >= hold_max
            if salida_por_rsi or salida_por_tiempo:
                exits_vals[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entries_vals[i]:
                en_posicion = True
                barras_en_posicion = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits