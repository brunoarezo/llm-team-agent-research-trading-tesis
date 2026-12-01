import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "k_caida": (1.0, 3.5, "float"),
    "v_mult": (1.2, 4.0, "float"),
    "h_max": (3, 48, "int"),
}


def indicators(df, n, k_caida, v_mult, h_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(n, min_periods=n).std()

    vol_mean = volume.rolling(n, min_periods=n).mean()
    vol_ratio = volume / vol_mean

    rango = high - low
    rango_seguro = rango.replace(0, np.nan)
    pos_en_rango = (close - low) / rango_seguro

    sma = close.rolling(n, min_periods=n).mean()

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    tr_mean = tr.rolling(n, min_periods=n).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["umbral_caida"] = -k_caida * ret_std
    out["vol_ratio"] = vol_ratio
    out["pos_en_rango"] = pos_en_rango
    out["sma"] = sma
    out["tr"] = tr
    out["tr_mean"] = tr_mean
    return out


def generate_signals(df, n, k_caida, v_mult, h_max):
    ind = indicators(df, n, k_caida, v_mult, h_max)

    close = df["close"]

    cond_caida = ind["ret"] < ind["umbral_caida"]
    cond_volumen = ind["vol_ratio"] > v_mult
    cond_sin_absorcion = ind["pos_en_rango"] < (1.0 / 3.0)

    setup = cond_caida & cond_volumen & cond_sin_absorcion
    setup = setup.fillna(False)

    entries = setup.shift(1).fillna(False).astype(bool)

    n_filas = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n_filas):
        if en_posicion:
            barras_en_posicion += 1
            salida_normalizacion = (
                pd.notna(ind["tr"].iloc[i])
                and pd.notna(ind["tr_mean"].iloc[i])
                and ind["tr"].iloc[i] < ind["tr_mean"].iloc[i]
            )
            salida_media = (
                pd.notna(ind["sma"].iloc[i]) and close.iloc[i] >= ind["sma"].iloc[i]
            )
            salida_tiempo = barras_en_posicion >= h_max

            if salida_media or salida_normalizacion or salida_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

        if entries.iloc[i] and not en_posicion:
            en_posicion = True
            barras_en_posicion = 0

    entries = entries & ~exits

    return entries, exits