import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_len": (30, 170, "int"),
    "umbral_entrada": (0.6, 0.95, "float"),
    "umbral_salida": (0.15, 0.5, "float"),
    "ma_len": (40, 160, "int"),
    "pendiente_lag": (8, 35, "int"),
}


def indicators(df, canal_len, umbral_entrada, umbral_salida, ma_len, pendiente_lag):
    close = df["close"]

    highest = df["high"].rolling(canal_len).max().shift(1)
    lowest = df["low"].rolling(canal_len).min().shift(1)

    rango = highest - lowest
    pos = (close - lowest) / rango.replace(0, np.nan)

    ma = close.rolling(ma_len).mean()
    ma_lag = ma.shift(pendiente_lag)
    pendiente = ma - ma_lag

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = highest
    out["donchian_low"] = lowest
    out["pos"] = pos
    out["ma"] = ma
    out["ma_lag"] = ma_lag
    out["pendiente"] = pendiente
    return out


def generate_signals(df, canal_len, umbral_entrada, umbral_salida, ma_len, pendiente_lag):
    ind = indicators(df, canal_len, umbral_entrada, umbral_salida, ma_len, pendiente_lag)

    pos = ind["pos"]
    pendiente_positiva = ind["pendiente"] > 0

    entries = (pos > umbral_entrada) & pendiente_positiva
    exits = (pos < umbral_salida) | (~pendiente_positiva)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits