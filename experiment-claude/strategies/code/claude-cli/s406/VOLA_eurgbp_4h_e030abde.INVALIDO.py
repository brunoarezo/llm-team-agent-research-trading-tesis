import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_corta": (3, 20, "int"),
    "vol_larga": (20, 150, "int"),
    "ratio_exp": (1.1, 3.0, "float"),
    "banda_k": (1.0, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, vol_corta, vol_larga, ratio_exp, banda_k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()

    std_corta = ret.rolling(vol_corta).std()
    std_larga = ret.rolling(vol_larga).std()
    ratio = std_corta / std_larga

    ma_larga = close.rolling(vol_larga).mean()
    price_std_larga = close.rolling(vol_larga).std()
    banda_inferior = ma_larga - banda_k * price_std_larga

    rango = high - low
    rango_prev = rango.shift(1)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["std_corta"] = std_corta
    out["std_larga"] = std_larga
    out["ratio_vol"] = ratio
    out["ma_larga"] = ma_larga
    out["price_std_larga"] = price_std_larga
    out["banda_inferior"] = banda_inferior
    out["rango"] = rango
    out["rango_prev"] = rango_prev
    return out


def generate_signals(df, vol_corta, vol_larga, ratio_exp, banda_k, hold_max):
    ind = indicators(df, vol_corta, vol_larga, ratio_exp, banda_k, hold_max)
    close = df["close"]

    cond_expansion = ind["ratio_vol"] > ratio_exp
    cond_banda = close < ind["banda_inferior"]
    cond_rango_creciente = ind["rango"] > ind["rango_prev"]

    raw_entry = (cond_expansion & cond_banda & cond_rango_creciente).fillna(False)

    cond_vuelve_media = close >= ind["ma_larga"]
    cond_ratio_normalizado = ind["ratio_vol"] < 1.0
    cond_exit_price = (cond_vuelve_media | cond_ratio_normalizado).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_arr = raw_entry.to_numpy()
    cond_exit_price_arr = cond_exit_price.to_numpy()

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida = cond_exit_price_arr[i] or barras_en_posicion >= hold_max
            if salida:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if raw_entry_arr[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits