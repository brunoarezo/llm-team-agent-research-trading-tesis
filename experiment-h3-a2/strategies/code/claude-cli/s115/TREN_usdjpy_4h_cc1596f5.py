import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (40, 80, "int"),
    "atr_n": (7, 21, "int"),
    "vol_n": (30, 90, "int"),
    "salida_n": (10, 30, "int"),
    "stop_atr": (1.5, 4.0, "float"),
}


def indicators(df, canal_n, atr_n, vol_n, salida_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_mediana = atr.rolling(vol_n, min_periods=vol_n).median()

    canal_alto = high.rolling(canal_n, min_periods=canal_n).max().shift(1)
    canal_bajo_salida = low.rolling(salida_n, min_periods=salida_n).min().shift(1)

    compresion_previa = (atr.shift(1) < atr_mediana.shift(1)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    out["canal_alto"] = canal_alto
    out["canal_bajo_salida"] = canal_bajo_salida
    out["compresion_previa"] = compresion_previa
    return out


def generate_signals(df, canal_n, atr_n, vol_n, salida_n, stop_atr):
    close = df["close"]
    ind = indicators(df, canal_n, atr_n, vol_n, salida_n, stop_atr)

    ruptura_alcista = close > ind["canal_alto"]
    compresion_ok = ind["compresion_previa"] > 0.5

    entradas = (ruptura_alcista & compresion_ok).fillna(False)

    salida_canal = close < ind["canal_bajo_salida"]

    entry_price = close.where(entradas).ffill()
    atr_en_entrada = ind["atr"].where(entradas).ffill()
    stop_price = entry_price - stop_atr * atr_en_entrada
    salida_stop = close < stop_price

    salidas = (salida_canal | salida_stop).fillna(False)

    entradas = entradas.reindex(df.index).fillna(False).astype(bool)
    salidas = salidas.reindex(df.index).fillna(False).astype(bool)

    return entradas, salidas