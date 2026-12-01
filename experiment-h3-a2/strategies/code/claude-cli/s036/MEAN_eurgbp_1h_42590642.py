import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "periodo": (5, 30, "int"),
    "k_atr": (1.0, 3.0, "float"),
    "horas_max": (4, 48, "int"),
    "vol_lookback": (10, 60, "int"),
}


def indicators(df, periodo, k_atr, horas_max, vol_lookback):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ema = close.ewm(span=periodo, adjust=False, min_periods=periodo).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(span=periodo, adjust=False, min_periods=periodo).mean()

    banda_inferior = ema - k_atr * atr

    vol_mediana = volume.rolling(window=vol_lookback, min_periods=vol_lookback).median()

    dist_ema = close - ema

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["atr"] = atr
    out["banda_inferior"] = banda_inferior
    out["vol_mediana"] = vol_mediana
    out["dist_ema"] = dist_ema
    return out


def generate_signals(df, periodo, k_atr, horas_max, vol_lookback):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    ind = indicators(df, periodo, k_atr, horas_max, vol_lookback)
    ema = ind["ema"]
    banda_inferior = ind["banda_inferior"]
    vol_mediana = ind["vol_mediana"]

    sobre_extendido = close < banda_inferior
    absorcion = close > open_
    volumen_real = volume > vol_mediana

    entries = sobre_extendido & absorcion & volumen_real
    entries = entries.fillna(False)

    retorno_media = close >= ema
    retorno_media = retorno_media.fillna(False)

    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    retorno_arr = retorno_media.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            if retorno_arr[i] or barras_en_posicion >= horas_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits