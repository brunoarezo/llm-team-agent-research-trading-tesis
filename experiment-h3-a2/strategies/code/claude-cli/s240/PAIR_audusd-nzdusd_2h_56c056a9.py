import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_larga": (60, 400, "int"),
    "ventana_corta": (3, 20, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "dispersion_min": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, ventana_larga, ventana_corta, umbral_z_entrada, umbral_z_salida, dispersion_min):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ratio = log_a - log_b

    media = ratio.rolling(window=ventana_larga, min_periods=ventana_larga).mean()
    desv = ratio.rolling(window=ventana_larga, min_periods=ventana_larga).std()

    z = (ratio - media) / desv

    ret_a = log_a.diff(ventana_corta)
    ret_b = log_b.diff(ventana_corta)

    abs_ret_a = ret_a.abs()
    abs_ret_b = ret_b.abs()

    ratio_disp_a_sobre_b = abs_ret_a / abs_ret_b.replace(0, np.nan)
    ratio_disp_b_sobre_a = abs_ret_b / abs_ret_a.replace(0, np.nan)

    idiosincratico = (ratio_disp_a_sobre_b > dispersion_min) | (ratio_disp_b_sobre_a > dispersion_min)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["abs_ret_a"] = abs_ret_a
    out["abs_ret_b"] = abs_ret_b
    out["idiosincratico"] = idiosincratico

    return out


def generate_signals(df_a, df_b, ventana_larga, ventana_corta, umbral_z_entrada, umbral_z_salida, dispersion_min):
    ind = indicators(df_a, df_b, ventana_larga, ventana_corta, umbral_z_entrada, umbral_z_salida, dispersion_min)

    z = ind["z"]
    idiosincratico = ind["idiosincratico"].fillna(False)

    z_valido = z.notna()

    entradas_largo = z_valido & idiosincratico & (z < -umbral_z_entrada)
    entradas_corto = z_valido & idiosincratico & (z > umbral_z_entrada)

    salidas_largo = z_valido & (z > -umbral_z_salida)
    salidas_corto = z_valido & (z < umbral_z_salida)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto