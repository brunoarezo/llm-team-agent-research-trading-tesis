import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (600, 1200, "int"),
    "umbral_z": (1.2, 3.0, "float"),
    "umbral_delta": (0.3, 1.5, "float"),
    "ventana_delta": (8, 30, "int"),
    "umbral_salida": (0.1, 0.8, "float"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    zscore = (spread - media) / desv.replace(0.0, np.nan)
    return spread, media, desv, zscore


def indicators(df_a, df_b, ventana, umbral_z, umbral_delta, ventana_delta, umbral_salida):
    spread, media, desv, zscore = _spread_zscore(df_a, df_b, ventana)
    delta_z = zscore - zscore.shift(ventana_delta)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = zscore
    out["delta_zscore"] = delta_z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_delta, ventana_delta, umbral_salida):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_delta, ventana_delta, umbral_salida)
    zscore = ind["zscore"]
    delta_z = ind["delta_zscore"]

    valid = zscore.notna() & delta_z.notna()

    entradas_largo = valid & (zscore < -umbral_z) & (delta_z < -umbral_delta)
    entradas_corto = valid & (zscore > umbral_z) & (delta_z > umbral_delta)

    # exclusividad estricta por construcción de los umbrales (no se solapan),
    # pero se refuerza explícitamente por seguridad ante empates numéricos.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = valid & (zscore >= -umbral_salida)
    salidas_corto = valid & (zscore <= umbral_salida)

    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)
    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto