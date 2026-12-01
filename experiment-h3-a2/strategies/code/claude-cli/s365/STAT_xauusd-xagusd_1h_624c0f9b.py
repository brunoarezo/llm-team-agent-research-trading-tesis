import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "umbral_z_stop": (2.5, 5.0, "float"),
    "pct_dispersion": (30.0, 70.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, pct_dispersion):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std().shift(1)

    z = (log_ratio - media) / desviacion

    ventana_regimen = 500
    percentil_disp = desviacion.rolling(window=ventana_regimen, min_periods=ventana_regimen).apply(
        lambda x: (x < x.iloc[-1]).sum() / len(x) * 100.0, raw=False
    )

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["percentil_disp"] = percentil_disp

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, pct_dispersion):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, pct_dispersion)

    z = ind["z"]
    z_prev = z.shift(1)

    regimen_activo = ind["percentil_disp"] >= pct_dispersion

    datos_validos = z.notna() & z_prev.notna() & ind["percentil_disp"].notna()

    cruce_abajo = (z_prev >= -umbral_z_entrada) & (z < -umbral_z_entrada)
    cruce_arriba = (z_prev <= umbral_z_entrada) & (z > umbral_z_entrada)

    entradas_largo = cruce_abajo & regimen_activo & datos_validos
    entradas_corto = cruce_arriba & regimen_activo & datos_validos

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = (z >= -umbral_z_salida) | (z <= -umbral_z_stop)
    salidas_corto = (z <= umbral_z_salida) | (z >= umbral_z_stop)

    salidas_largo = salidas_largo & datos_validos
    salidas_corto = salidas_corto & datos_validos

    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)
    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto