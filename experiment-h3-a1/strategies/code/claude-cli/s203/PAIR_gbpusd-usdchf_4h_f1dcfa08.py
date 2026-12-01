import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_larga": (100, 400, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "disp_min": (0.5, 1.5, "float"),
}


def _prod_stats(df_a, df_b, ventana, ventana_larga):
    prod = df_a["close"] * df_b["close"]
    media = prod.rolling(window=ventana, min_periods=ventana).mean()
    desv = prod.rolling(window=ventana, min_periods=ventana).std()
    desv_larga = prod.rolling(window=ventana_larga, min_periods=ventana_larga).mean().rolling(
        window=ventana_larga, min_periods=ventana_larga
    ).std()
    # desv_larga como referencia de dispersión de largo plazo del producto,
    # calculada solo con datos hasta la barra actual (rolling, sin centrar).
    desv_larga_ref = prod.rolling(window=ventana_larga, min_periods=ventana_larga).std()
    z = (prod - media) / desv
    return prod, media, desv, desv_larga_ref, z


def indicators(df_a, df_b, ventana, ventana_larga, umbral_z_entrada, umbral_z_salida, disp_min):
    prod, media, desv, desv_larga_ref, z = _prod_stats(df_a, df_b, ventana, ventana_larga)

    out = pd.DataFrame(index=df_a.index)
    out["prod"] = prod
    out["media"] = media
    out["desv"] = desv
    out["desv_larga_ref"] = desv_larga_ref
    out["z"] = z
    out["dispersion_ratio"] = desv / desv_larga_ref
    out["regimen_vivo"] = out["dispersion_ratio"] > disp_min
    return out


def generate_signals(df_a, df_b, ventana, ventana_larga, umbral_z_entrada, umbral_z_salida, disp_min):
    prod, media, desv, desv_larga_ref, z = _prod_stats(df_a, df_b, ventana, ventana_larga)

    dispersion_ratio = desv / desv_larga_ref
    regimen_vivo = dispersion_ratio > disp_min

    valid = z.notna() & dispersion_ratio.notna()

    barato = valid & regimen_vivo & (z < -umbral_z_entrada)
    caro = valid & regimen_vivo & (z > umbral_z_entrada)

    entradas_largo = barato & (~caro)
    entradas_corto = caro & (~barato)

    z_out = z.abs() < umbral_z_salida
    salidas_largo = z_out.fillna(False)
    salidas_corto = z_out.fillna(False)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto