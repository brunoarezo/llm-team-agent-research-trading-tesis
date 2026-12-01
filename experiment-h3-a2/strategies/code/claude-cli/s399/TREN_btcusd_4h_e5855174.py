import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "canal_bars": (15, 70, "int"),
    "ma_largo": (80, 220, "int"),
    "pendiente_bars": (5, 40, "int"),
    "vol_max": (0.015, 0.06, "float"),
    "salida_bars": (5, 25, "int"),
}


def indicators(df, canal_bars, ma_largo, pendiente_bars, vol_max, salida_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_alto = high.shift(1).rolling(canal_bars).max()
    canal_bajo_salida = low.shift(1).rolling(salida_bars).max() * 0 + low.shift(1).rolling(salida_bars).min()

    ma_larga = close.rolling(ma_largo).mean()
    ma_larga_prev = ma_larga.shift(pendiente_bars)
    pendiente_ma = ma_larga - ma_larga_prev

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    vol_rel = atr14 / close

    out = pd.DataFrame(index=df.index)
    out["canal_alto"] = canal_alto
    out["canal_bajo_salida"] = canal_bajo_salida
    out["ma_larga"] = ma_larga
    out["pendiente_ma"] = pendiente_ma
    out["vol_rel"] = vol_rel
    return out


def generate_signals(df, canal_bars, ma_largo, pendiente_bars, vol_max, salida_bars):
    ind = indicators(df, canal_bars, ma_largo, pendiente_bars, vol_max, salida_bars)
    close = df["close"]

    ruptura = close > ind["canal_alto"]
    tendencia_alcista = ind["pendiente_ma"] > 0
    vol_ok = ind["vol_rel"] < vol_max

    entries = ruptura & tendencia_alcista & vol_ok
    entries = entries.fillna(False)

    salida_canal = close < ind["canal_bajo_salida"]
    salida_ma = close < ind["ma_larga"]

    exits = salida_canal | salida_ma
    exits = exits.fillna(False)

    return entries, exits