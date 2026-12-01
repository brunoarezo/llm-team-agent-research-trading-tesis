import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_len": (20, 220, "int"),
    "umbral_entrada": (0.55, 0.92, "float"),
    "umbral_salida": (0.15, 0.55, "float"),
    "ma_len": (80, 350, "int"),
}


def indicators(df, canal_len, umbral_entrada, umbral_salida, ma_len):
    high_prev = df["high"].shift(1)
    low_prev = df["low"].shift(1)

    donchian_max = high_prev.rolling(canal_len).max()
    donchian_min = low_prev.rolling(canal_len).min()

    rango = donchian_max - donchian_min
    close_prev = df["close"].shift(1)

    pos = (close_prev - donchian_min) / rango
    pos = pos.where(rango > 0)

    ma = df["close"].rolling(ma_len).mean().shift(1)

    out = pd.DataFrame(index=df.index)
    out["donchian_max"] = donchian_max
    out["donchian_min"] = donchian_min
    out["pos"] = pos
    out["ma"] = ma
    out["close_prev"] = close_prev
    return out


def generate_signals(df, canal_len, umbral_entrada, umbral_salida, ma_len):
    ind = indicators(df, canal_len, umbral_entrada, umbral_salida, ma_len)

    pos = ind["pos"]
    ma = ind["ma"]
    close_prev = ind["close_prev"]

    valido = pos.notna() & ma.notna()

    entries = valido & (pos > umbral_entrada) & (close_prev > ma)
    exits = valido & ((pos < umbral_salida) | (close_prev < ma))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits