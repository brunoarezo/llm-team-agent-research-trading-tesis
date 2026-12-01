import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 100, "int"),
    "z_in": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ma_n, z_in, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ma_n, min_periods=ma_n).mean()
    std = spread.rolling(window=ma_n, min_periods=ma_n).std()
    zscore = (spread - media) / std

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ma_n, z_in, hold_max):
    ind = indicators(df_a, df_b, ma_n, z_in, hold_max)
    spread = ind["spread"]
    media = ind["media"]
    zscore = ind["zscore"]

    spread_prev = spread.shift(1)
    media_prev = media.shift(1)

    entrada_larga_raw = (zscore < -z_in).fillna(False).to_numpy()
    entrada_corta_raw = (zscore > z_in).fillna(False).to_numpy()
    cruce_arriba = ((spread_prev < media_prev) & (spread >= media)).fillna(False).to_numpy()
    cruce_abajo = ((spread_prev > media_prev) & (spread <= media)).fillna(False).to_numpy()

    n = len(df_a)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0
    barras_en_pos = 0

    for i in range(n):
        if posicion == 0:
            if entrada_larga_raw[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entrada_corta_raw[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if cruce_arriba[i] or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cruce_abajo[i] or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )