import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "ventana_larga": (100, 500, "int"),
    "max_deriva": (1.5, 4.0, "float"),
}


def _spread_stats(df_a, df_b, ventana, ventana_larga):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a - log_b

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desv

    media_larga = r.rolling(window=ventana_larga, min_periods=ventana_larga).mean()
    desv_larga = r.rolling(window=ventana_larga, min_periods=ventana_larga).std()
    deriva = (r - media_larga) / desv_larga

    return r, media, desv, z, media_larga, desv_larga, deriva


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, ventana_larga, max_deriva):
    r, media, desv, z, media_larga, desv_larga, deriva = _spread_stats(
        df_a, df_b, ventana, ventana_larga
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = r
    out["media_movil"] = media
    out["desv_tipica"] = desv
    out["z_score"] = z
    out["media_larga"] = media_larga
    out["desv_larga"] = desv_larga
    out["deriva_z"] = deriva
    out["filtro_estacionario"] = deriva.abs() < max_deriva

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, ventana_larga, max_deriva):
    r, media, desv, z, media_larga, desv_larga, deriva = _spread_stats(
        df_a, df_b, ventana, ventana_larga
    )

    valido = z.notna() & deriva.notna()
    filtro_estacionario = deriva.abs() < max_deriva

    spread_barato = valido & filtro_estacionario & (z < -umbral_z)
    spread_caro = valido & filtro_estacionario & (z > umbral_z)
    salida_zona = valido & (z.abs() < umbral_salida)

    entradas_largo = spread_barato
    entradas_corto = spread_caro
    salidas_largo = salida_zona & (~entradas_largo)
    salidas_corto = salida_zona & (~entradas_corto)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto