import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "min_disp": (0.0005, 0.01, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, z_win, z_entrada, z_salida, min_disp, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    desv = log_ratio.rolling(window=z_win, min_periods=z_win).std()

    z_score = (log_ratio - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z_score"] = z_score
    return out


def generate_signals(df_a, df_b, z_win, z_entrada, z_salida, min_disp, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entrada, z_salida, min_disp, hold_max)
    z = ind["z_score"]
    desv = ind["desv"]

    valido = z.notna() & desv.notna()
    amplitud_ok = desv > min_disp

    entradas_largo = valido & amplitud_ok & (z < -z_entrada)
    entradas_corto = valido & amplitud_ok & (z > z_entrada)

    abs_z = z.abs()
    cruce_salida = valido & (abs_z <= z_salida)

    n = len(df_a)
    idx = df_a.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    cruce_salida_arr = cruce_salida.to_numpy()

    out_largo = np.zeros(n, dtype=bool)
    out_corto = np.zeros(n, dtype=bool)
    in_largo_final = np.zeros(n, dtype=bool)
    in_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if cruce_salida_arr[i] or barras_en_pos >= hold_max:
                out_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cruce_salida_arr[i] or barras_en_pos >= hold_max:
                out_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(out_largo, index=idx)
    salidas_corto = pd.Series(out_corto, index=idx)

    # Evitar señal de entrada en la misma barra en la que ya hay posición contraria abierta
    # (las entradas ya son mutuamente excluyentes por construcción: z no puede ser
    # simultáneamente < -z_entrada y > +z_entrada)
    entradas_largo = entradas_largo & ~entradas_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto