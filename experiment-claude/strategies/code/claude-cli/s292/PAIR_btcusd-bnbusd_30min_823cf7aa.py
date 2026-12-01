import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_larga_mult": (2, 6, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "k_regimen": (0.5, 3.0, "float"),
}


def indicators(df_a, df_b, ventana, ventana_larga_mult, umbral_z_entrada, umbral_z_salida, k_regimen):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)

    ventana_larga = ventana * ventana_larga_mult

    media_corta = ratio.rolling(ventana, min_periods=ventana).mean()
    desv_corta = ratio.rolling(ventana, min_periods=ventana).std()

    media_larga = ratio.rolling(ventana_larga, min_periods=ventana_larga).mean()
    desv_larga = ratio.rolling(ventana_larga, min_periods=ventana_larga).std()

    z = (ratio - media_corta) / desv_corta

    deriva = (media_corta - media_larga).abs()
    umbral_deriva = k_regimen * desv_larga
    filtro_regimen = deriva < umbral_deriva

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media_corta"] = media_corta
    out["desv_corta"] = desv_corta
    out["media_larga"] = media_larga
    out["desv_larga"] = desv_larga
    out["z"] = z
    out["deriva"] = deriva
    out["umbral_deriva"] = umbral_deriva
    out["filtro_regimen"] = filtro_regimen
    return out


def generate_signals(df_a, df_b, ventana, ventana_larga_mult, umbral_z_entrada, umbral_z_salida, k_regimen):
    ind = indicators(df_a, df_b, ventana, ventana_larga_mult, umbral_z_entrada, umbral_z_salida, k_regimen)

    z = ind["z"]
    filtro_regimen = ind["filtro_regimen"].fillna(False)

    valido = z.notna()

    entradas_largo = valido & filtro_regimen & (z < -umbral_z_entrada)
    entradas_corto = valido & filtro_regimen & (z > umbral_z_entrada)

    salidas_largo = valido & (z > -umbral_z_salida)
    salidas_corto = valido & (z < umbral_z_salida)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto