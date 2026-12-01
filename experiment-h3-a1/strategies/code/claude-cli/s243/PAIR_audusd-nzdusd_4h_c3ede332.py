import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "vol_window": (20, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_window):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    ret_a_acum = ret_a.rolling(ventana).sum()
    ret_b_acum = ret_b.rolling(ventana).sum()

    diff = ret_a_acum - ret_b_acum
    diff_media = diff.rolling(ventana).mean()
    diff_std = diff.rolling(ventana).std()

    z = (diff - diff_media) / diff_std.replace(0, np.nan)

    # coherencia direccional: ambas patas mueven en el mismo sentido
    coherente = (ret_a_acum * ret_b_acum) > 0

    # volatilidad realizada del diferencial (retorno bar-a-bar, no acumulado)
    ret_diff = ret_a - ret_b
    vol_diff = ret_diff.rolling(ventana).std()
    vol_mediana = vol_diff.rolling(vol_window).median()
    vol_baja = vol_diff < vol_mediana

    out = pd.DataFrame(index=df_a.index)
    out["ret_a_acum"] = ret_a_acum
    out["ret_b_acum"] = ret_b_acum
    out["diff"] = diff
    out["diff_media"] = diff_media
    out["diff_std"] = diff_std
    out["z"] = z
    out["coherente"] = coherente
    out["vol_diff"] = vol_diff
    out["vol_mediana"] = vol_mediana
    out["vol_baja"] = vol_baja

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_window):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_window)

    z = ind["z"]
    coherente = ind["coherente"]
    vol_baja = ind["vol_baja"]

    condicion_base = coherente & vol_baja

    entradas_largo = (z < -umbral_z) & condicion_base
    entradas_corto = (z > umbral_z) & condicion_base

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    z_valido = z.fillna(0.0)

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df_a.index
    z_vals = z_valido.values
    z_isnan = z.isna().values
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values

    sal_largo_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)
    ent_largo_arr = np.zeros(n, dtype=bool)
    ent_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        zi_nan = z_isnan[i]

        if en_largo:
            barras_en_pos += 1
            salir = (not zi_nan and zi > -umbral_salida) or (barras_en_pos >= hold_max)
            if salir:
                sal_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = (not zi_nan and zi < umbral_salida) or (barras_en_pos >= hold_max)
            if salir:
                sal_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_vals[i]:
                ent_largo_arr[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                ent_corto_arr[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_final = pd.Series(ent_largo_arr, index=idx)
    entradas_corto_final = pd.Series(ent_corto_arr, index=idx)
    salidas_largo_final = pd.Series(sal_largo_arr, index=idx)
    salidas_corto_final = pd.Series(sal_corto_arr, index=idx)

    return entradas_largo_final, salidas_largo_final, entradas_corto_final, salidas_corto_final