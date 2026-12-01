import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "min_disloc": (0.001, 0.02, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, min_disloc, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    s = log_a - log_b

    media = s.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0).shift(1)

    d = s - media
    z = d / desv.replace(0, np.nan)

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["media"] = media
    out["desv"] = desv
    out["d"] = d
    out["z"] = z
    out["abs_d"] = d.abs()

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, min_disloc, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, min_disloc, hold_max)

    z = ind["z"]
    abs_d = ind["abs_d"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    abs_d_vals = abs_d.to_numpy()

    valido = ~np.isnan(z_vals)

    cond_barato = valido & (z_vals < -umbral_z) & (abs_d_vals > min_disloc)
    cond_caro = valido & (z_vals > umbral_z) & (abs_d_vals > min_disloc)
    cond_cierre_z = valido & (np.abs(z_vals) < z_salida)

    en_largo = np.zeros(n, dtype=bool)
    en_corto = np.zeros(n, dtype=bool)
    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        salida_emitida = False

        if posicion == 1:
            barras_en_pos += 1
            if cond_cierre_z[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
                salida_emitida = True
        elif posicion == -1:
            barras_en_pos += 1
            if cond_cierre_z[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0
                salida_emitida = True

        if posicion == 0 and not salida_emitida:
            if cond_barato[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_caro[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto