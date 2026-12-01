import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "n_disloc": (2, 12, "int"),
    "ratio_disloc": (1.2, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, n_disloc, ratio_disloc, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()
    z = (spread - media) / desv

    r_a = close_a.pct_change(n_disloc)
    r_b = close_b.pct_change(n_disloc)

    abs_r_a = r_a.abs()
    abs_r_b = r_b.abs()

    denom = abs_r_b.replace(0, np.nan)
    ratio_a_sobre_b = abs_r_a / denom

    libra_dislocada = ratio_a_sobre_b > ratio_disloc

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["r_gbp"] = r_a
    out["r_eur"] = r_b
    out["ratio_disloc_obs"] = ratio_a_sobre_b
    out["libra_dislocada"] = libra_dislocada

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, n_disloc, ratio_disloc, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, n_disloc, ratio_disloc, hold_max)

    z = ind["z"]
    libra_dislocada = ind["libra_dislocada"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    disl_vals = libra_dislocada.values

    valid = ~np.isnan(z_vals)

    barato = valid & (z_vals < -umbral_z) & disl_vals
    caro = valid & (z_vals > umbral_z) & disl_vals
    salida_zona = valid & (np.abs(z_vals) < 1.0)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if barato[i]:
                posicion = 1
                barras_en_pos = 0
                entradas_largo_arr[i] = True
            elif caro[i]:
                posicion = -1
                barras_en_pos = 0
                entradas_corto_arr[i] = True
        else:
            barras_en_pos += 1
            debe_salir = salida_zona[i] or (barras_en_pos >= hold_max)
            if debe_salir:
                if posicion == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto