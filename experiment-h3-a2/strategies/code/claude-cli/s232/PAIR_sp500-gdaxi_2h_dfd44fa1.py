import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _zscore(df_a, df_b, z_win):
    close_a = df_a["close"]
    close_b = df_b["close"]

    common_index = close_a.index.intersection(close_b.index)
    close_a = close_a.reindex(common_index)
    close_b = close_b.reindex(common_index)

    r_a = np.log(close_a / close_a.shift(z_win))
    r_b = np.log(close_b / close_b.shift(z_win))

    d = r_b - r_a

    media = d.rolling(window=z_win, min_periods=z_win).mean()
    desviacion = d.rolling(window=z_win, min_periods=z_win).std()

    z = (d - media) / desviacion

    return r_a, r_b, d, media, desviacion, z


def indicators(df_a, df_b, z_win, z_entrada, z_salida, hold_max):
    r_a, r_b, d, media, desviacion, z = _zscore(df_a, df_b, z_win)

    out = pd.DataFrame(index=z.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["spread"] = d
    out["spread_media"] = media
    out["spread_desviacion"] = desviacion
    out["z"] = z
    return out


def generate_signals(df_a, df_b, z_win, z_entrada, z_salida, hold_max):
    _, _, _, _, _, z = _zscore(df_a, df_b, z_win)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_en_posicion = 0

    z_vals = z.values
    idx = z.index

    for i in range(len(idx)):
        zi = z_vals[i]

        if math.isnan(zi):
            if en_largo:
                barras_en_posicion += 1
            elif en_corto:
                barras_en_posicion += 1
            continue

        if en_largo:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_posicion = 0
            continue

        if en_corto:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_posicion = 0
            continue

        if zi < -z_entrada:
            entradas_largo.iloc[i] = True
            en_largo = True
            barras_en_posicion = 0
        elif zi > z_entrada:
            entradas_corto.iloc[i] = True
            en_corto = True
            barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto