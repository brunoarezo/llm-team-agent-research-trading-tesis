import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_lenta": (50, 150, "int"),
    "ma_pendiente_barras": (5, 20, "int"),
    "rsi_n": (7, 21, "int"),
    "rsi_umbral": (30.0, 50.0, "float"),
    "hold_max": (10, 60, "int"),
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


def indicators(df, ma_lenta, ma_pendiente_barras, rsi_n, rsi_umbral, hold_max):
    close = df["close"]

    ma_slow = close.rolling(window=ma_lenta, min_periods=ma_lenta).mean()
    ma_slow_prev = ma_slow.shift(ma_pendiente_barras)
    ma_pendiente = ma_slow - ma_slow_prev

    rsi = _rsi(close, rsi_n)

    tendencia_alcista = (close > ma_slow) & (ma_pendiente > 0.0)
    retroceso = rsi < rsi_umbral

    out = pd.DataFrame(index=df.index)
    out["ma_slow"] = ma_slow
    out["ma_pendiente"] = ma_pendiente
    out["rsi"] = rsi
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["retroceso"] = retroceso.astype(float)
    return out


def generate_signals(df, ma_lenta, ma_pendiente_barras, rsi_n, rsi_umbral, hold_max):
    ind = indicators(df, ma_lenta, ma_pendiente_barras, rsi_n, rsi_umbral, hold_max)
    close = df["close"]

    ma_slow = ind["ma_slow"]
    rsi = ind["rsi"]

    condicion = ind["tendencia_alcista"].astype(bool) & ind["retroceso"].astype(bool)
    condicion_prev = condicion.shift(1, fill_value=False)

    entradas = condicion & (~condicion_prev)
    entradas = entradas.fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    rsi_vals = rsi.to_numpy()
    close_vals = close.to_numpy()
    ma_slow_vals = ma_slow.to_numpy()
    entradas_vals = entradas.to_numpy()

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            rsi_i = rsi_vals[i]
            salida_rsi = (not np.isnan(rsi_i)) and rsi_i > 55.0
            ma_i = ma_slow_vals[i]
            salida_tendencia = (not np.isnan(ma_i)) and close_vals[i] < ma_i
            salida_tiempo = barras_en_posicion >= hold_max

            if salida_rsi or salida_tendencia or salida_tiempo:
                salidas.iat[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if (not en_posicion) and entradas_vals[i]:
            en_posicion = True
            barras_en_posicion = 0

    return entradas, salidas