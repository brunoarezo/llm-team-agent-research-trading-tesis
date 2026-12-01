import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (80, 260, "int"),
    "ma_corto": (10, 40, "int"),
    "rsi_n": (7, 21, "int"),
    "rsi_umbral": (35.0, 55.0, "float"),
    "hold_max": (6, 30, "int"),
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


def indicators(df, ma_largo, ma_corto, rsi_n, rsi_umbral, hold_max):
    close = df["close"]

    ma_larga = close.rolling(ma_largo, min_periods=ma_largo).mean()
    ma_corta = close.rolling(ma_corto, min_periods=ma_corto).mean()
    ma_larga_prev = ma_larga.shift(ma_largo)
    ma_larga_subiendo = ma_larga > ma_larga_prev

    rsi = _rsi(close, rsi_n)

    estructura_alcista = (close > ma_larga) & ma_larga_subiendo
    retroceso_somero = (close < ma_corta) | (rsi < rsi_umbral)

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga
    out["ma_corta"] = ma_corta
    out["ma_larga_prev"] = ma_larga_prev
    out["rsi"] = rsi
    out["estructura_alcista"] = estructura_alcista
    out["retroceso_somero"] = retroceso_somero
    return out


def generate_signals(df, ma_largo, ma_corto, rsi_n, rsi_umbral, hold_max):
    ind = indicators(df, ma_largo, ma_corto, rsi_n, rsi_umbral, hold_max)
    close = df["close"]

    entradas_raw = ind["estructura_alcista"] & ind["retroceso_somero"]

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = entradas_raw.to_numpy()
    close_arr = close.to_numpy()
    ma_corta_arr = ind["ma_corta"].to_numpy()
    ma_larga_arr = ind["ma_larga"].to_numpy()

    entradas_out = np.zeros(n, dtype=bool)
    salidas_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entradas_arr[i] and not np.isnan(ma_larga_arr[i]) and not np.isnan(ma_corta_arr[i]):
                entradas_out[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            recupero_ma_corta = (not np.isnan(ma_corta_arr[i])) and (close_arr[i] > ma_corta_arr[i])
            tiempo_agotado = barras_en_posicion >= hold_max
            invalidacion = (not np.isnan(ma_larga_arr[i])) and (close_arr[i] < ma_larga_arr[i])

            if recupero_ma_corta or tiempo_agotado or invalidacion:
                salidas_out[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entradas = pd.Series(entradas_out, index=df.index)
    salidas = pd.Series(salidas_out, index=df.index)

    return entradas, salidas