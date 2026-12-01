import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (15, 60, "int"),
    "k_vol": (1.0, 3.0, "float"),
    "n_vol": (10, 40, "int"),
    "n_salida": (5, 30, "int"),
    "hold_max": (20, 120, "int"),
}


def indicators(df, n_canal, k_vol, n_vol, n_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    canal_max = high.shift(1).rolling(window=n_canal, min_periods=n_canal).max()
    canal_min_salida = low.shift(1).rolling(window=n_salida, min_periods=n_salida).min()
    vol_media = volume.shift(1).rolling(window=n_vol, min_periods=n_vol).mean()
    vol_ratio = volume / vol_media

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min_salida"] = canal_min_salida
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["close"] = close
    return out


def generate_signals(df, n_canal, k_vol, n_vol, n_salida, hold_max):
    ind = indicators(df, n_canal, k_vol, n_vol, n_salida, hold_max)

    ruptura = ind["close"] > ind["canal_max"]
    participacion = ind["vol_ratio"] > k_vol
    entrada_cruda = (ruptura & participacion).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = ind["close"].to_numpy()
    canal_min_vals = ind["canal_min_salida"].to_numpy()
    entrada_vals = entrada_cruda.to_numpy()

    en_posicion = False
    barras_en_pos = 0

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            salida_canal = (
                not np.isnan(canal_min_vals[i]) and close_vals[i] < canal_min_vals[i]
            )
            salida_tiempo = barras_en_pos >= hold_max
            if salida_canal or salida_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0
        else:
            if entrada_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_pos = 0

    return entries, exits