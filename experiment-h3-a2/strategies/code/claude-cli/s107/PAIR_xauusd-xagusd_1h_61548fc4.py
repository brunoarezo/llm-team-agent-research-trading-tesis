import pandas as pd
import numpy as np

PARAM_SPACE = {
    "anchor_n": (300, 900, "int"),
    "z_entry": (1.5, 3.5, "float"),
    "z_exit": (0.2, 1.2, "float"),
    "hold_max": (100, 500, "int"),
}


def indicators(df_a, df_b, anchor_n, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(window=anchor_n, min_periods=anchor_n).mean()
    desviacion = r.rolling(window=anchor_n, min_periods=anchor_n).std()

    d = r - media
    z = d / desviacion.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media_larga"] = media
    out["desviacion_larga"] = desviacion
    out["d"] = d
    out["z"] = z
    return out


def generate_signals(df_a, df_b, anchor_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, anchor_n, z_entry, z_exit, hold_max)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi <= -z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi >= z_entry:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -z_exit or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= z_exit or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto