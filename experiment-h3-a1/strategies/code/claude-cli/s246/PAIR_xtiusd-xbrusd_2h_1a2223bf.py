import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.2, 1.2, "float"),
    "sd_min": (0.5, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, sd_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    mediana_desv_larga = desv.expanding(min_periods=ventana).median()

    dispersion_suficiente = desv > (sd_min * mediana_desv_larga)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["mediana_desv_larga"] = mediana_desv_larga
    out["dispersion_suficiente"] = dispersion_suficiente

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, sd_min, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, sd_min, hold_max)

    z = ind["z"]
    disp_ok = ind["dispersion_suficiente"].fillna(False)

    z_valido = z.notna()

    barato = (z < -z_entrada) & disp_ok & z_valido
    caro = (z > z_entrada) & disp_ok & z_valido

    entradas_largo = barato & ~caro
    entradas_corto = caro & ~barato

    salidas_por_z_largo = (z >= -z_salida) & z_valido
    salidas_por_z_corto = (z <= z_salida) & z_valido

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    sal_z_largo_arr = salidas_por_z_largo.to_numpy()
    sal_z_corto_arr = salidas_por_z_corto.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)
    entradas_largo_final = np.zeros(n, dtype=bool)
    entradas_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if sal_z_largo_arr[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if sal_z_corto_arr[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if entradas_largo_arr[i]:
                entradas_largo_final[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                entradas_corto_final[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_out = pd.Series(entradas_largo_final, index=df_a.index)
    salidas_largo_out = pd.Series(salidas_largo_arr, index=df_a.index)
    entradas_corto_out = pd.Series(entradas_corto_final, index=df_a.index)
    salidas_corto_out = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo_out, salidas_largo_out, entradas_corto_out, salidas_corto_out