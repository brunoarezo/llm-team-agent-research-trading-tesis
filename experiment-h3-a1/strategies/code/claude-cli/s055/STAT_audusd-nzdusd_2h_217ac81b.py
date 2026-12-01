import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_ruptura": (2.5, 5.0, "float"),
    "percentil_vol": (60.0, 95.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_ruptura, percentil_vol):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desvio

    ventana_historia = ventana * 4
    percentil_rango = desvio.rolling(
        window=ventana_historia, min_periods=ventana_historia
    ).quantile(percentil_vol / 100.0)

    filtro_estable = desvio <= percentil_rango

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = zscore
    out["percentil_rango"] = percentil_rango
    out["filtro_estable"] = filtro_estable
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_ruptura, percentil_vol):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_ruptura, percentil_vol)

    z = ind["zscore"]
    estable = ind["filtro_estable"].fillna(False)
    valido = z.notna()

    entradas_largo = valido & estable & (z < -umbral_z)
    entradas_corto = valido & estable & (z > umbral_z)

    z_prev = z.shift(1)
    cruce_reversion = valido & z_prev.notna() & (z_prev.abs() >= umbral_salida) & (z.abs() < umbral_salida)
    ruptura = valido & (z.abs() > umbral_ruptura)

    salidas_largo = cruce_reversion | ruptura
    salidas_corto = cruce_reversion | ruptura

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    solapa = entradas_largo & entradas_corto
    if solapa.any():
        entradas_largo = entradas_largo & ~solapa
        entradas_corto = entradas_corto & ~solapa

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto