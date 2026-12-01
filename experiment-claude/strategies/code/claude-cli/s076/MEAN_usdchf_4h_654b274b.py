import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "k": (1.0, 3.5, "float"),
    "down_n": (3, 8, "int"),
    "max_hold": (3, 15, "int"),
}


def indicators(df, ma_n, k, down_n, max_hold):
    close = df["close"]

    media_movil = close.rolling(window=ma_n, min_periods=ma_n).mean().shift(1)
    desviacion_tipica = close.rolling(window=ma_n, min_periods=ma_n).std().shift(1)
    banda = media_movil - k * desviacion_tipica

    close_prev = close.shift(1)
    bajista = (close_prev < close_prev.shift(1)).astype(float)
    n_bajistas = bajista.rolling(window=down_n, min_periods=down_n).sum()

    out = pd.DataFrame(index=df.index)
    out["media_movil"] = media_movil
    out["desviacion_tipica"] = desviacion_tipica
    out["banda"] = banda
    out["n_bajistas"] = n_bajistas
    out["close_vs_banda"] = close - banda
    out["close_vs_media"] = close - media_movil

    return out


def generate_signals(df, ma_n, k, down_n, max_hold):
    close = df["close"]
    ind = indicators(df, ma_n, k, down_n, max_hold)

    banda = ind["banda"]
    media_movil = ind["media_movil"]
    n_bajistas = ind["n_bajistas"]

    cond_banda = close < banda
    cond_secuencia = n_bajistas >= (down_n - 1)

    entries = (cond_banda & cond_secuencia).fillna(False)

    valid = banda.notna() & media_movil.notna()
    entries = entries & valid

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    media_arr = media_movil.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida_media = (not np.isnan(media_arr[i])) and (close_arr[i] > media_arr[i])
            salida_tiempo = barras_en_posicion >= max_hold
            if salida_media or salida_tiempo:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits