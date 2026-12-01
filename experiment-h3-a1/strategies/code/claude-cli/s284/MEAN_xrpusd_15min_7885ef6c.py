import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras": (2, 8, "int"),
    "k": (0.5, 3.5, "float"),
    "vol_lookback": (10, 60, "int"),
    "mult_vol": (1.2, 4.0, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, n_barras, k, vol_lookback, mult_vol, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret_1 = close.pct_change(1)
    ret_n = close / close.shift(n_barras) - 1.0

    vol_std_1b = ret_1.rolling(vol_lookback).std()
    umbral_ret = -k * vol_std_1b * math.sqrt(n_barras)

    vol_media = volume.rolling(vol_lookback).mean()
    umbral_volumen = mult_vol * vol_media

    ma_precio = close.rolling(vol_lookback).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["umbral_ret"] = umbral_ret
    out["volumen"] = volume
    out["umbral_volumen"] = umbral_volumen
    out["ma_precio"] = ma_precio
    return out


def generate_signals(df, n_barras, k, vol_lookback, mult_vol, hold_max):
    ind = indicators(df, n_barras, k, vol_lookback, mult_vol, hold_max)
    close = df["close"]

    cond_caida = ind["ret_n"] < ind["umbral_ret"]
    cond_volumen = ind["volumen"] > ind["umbral_volumen"]

    entries = (cond_caida & cond_volumen).fillna(False)

    cruce_arriba = (close > ind["ma_precio"]) & (close.shift(1) <= ind["ma_precio"].shift(1))
    cruce_arriba = cruce_arriba.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entries_arr = entries.to_numpy()
    cruce_arr = cruce_arriba.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_pos = 0

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if cruce_arr[i] or barras_en_pos >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits