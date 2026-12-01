import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_largo": (100, 400, "int"),
    "rsi_n": (5, 30, "int"),
    "rsi_entrada": (20.0, 45.0, "float"),
    "rsi_salida": (50.0, 75.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _rsi(close, rsi_n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / rsi_n, adjust=False, min_periods=rsi_n).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_n, adjust=False, min_periods=rsi_n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, sma_largo, rsi_n, rsi_entrada, rsi_salida, hold_max):
    close = df["close"]
    sma = close.rolling(window=sma_largo, min_periods=sma_largo).mean()
    rsi = _rsi(close, rsi_n)
    regimen_carry = close > sma

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma
    out["rsi"] = rsi
    out["regimen_carry"] = regimen_carry.astype(float)
    return out


def generate_signals(df, sma_largo, rsi_n, rsi_entrada, rsi_salida, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, sma_largo, rsi_n, rsi_entrada, rsi_salida, hold_max)
    sma = ind["sma_largo"]
    rsi = ind["rsi"]

    regimen_carry = close > sma
    retroceso = rsi < rsi_entrada
    reanudacion = close > open_

    entries_raw = regimen_carry & retroceso & reanudacion
    salida_rsi = rsi > rsi_salida

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_raw_vals = entries_raw.to_numpy()
    salida_rsi_vals = salida_rsi.to_numpy()

    for i in range(n):
        if not en_posicion:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if salida_rsi_vals[i] or barras_en_posicion >= hold_max:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits