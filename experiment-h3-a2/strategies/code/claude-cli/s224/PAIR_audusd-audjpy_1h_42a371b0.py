import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_norm": (10, 100, "int"),
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, n_norm, z_n, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    norm_a = close_a / close_a.shift(n_norm)
    norm_b = close_b / close_b.shift(n_norm)

    ratio = norm_a / norm_b
    media = ratio.rolling(z_n).mean()
    desv = ratio.rolling(z_n).std()
    zscore = (ratio - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, n_norm, z_n, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, n_norm, z_n, z_entrada, z_salida, hold_max)
    z = ind["zscore"].values
    n = len(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        if posicion == 1:
            barras_en_pos += 1
            debe_salir = (zi > -z_salida) or (barras_en_pos >= hold_max)
            if debe_salir:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
                if zi > z_entrada:
                    entradas_corto[i] = True
                    posicion = -1
                    barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            debe_salir = (zi < z_salida) or (barras_en_pos >= hold_max)
            if debe_salir:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0
                if zi < -z_entrada:
                    entradas_largo[i] = True
                    posicion = 1
                    barras_en_pos = 0

        else:
            if zi < -z_entrada:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )