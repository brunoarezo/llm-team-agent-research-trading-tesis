import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 300, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "vol_max_ratio": (1.5, 4.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, vol_max_ratio):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    ret_spread = spread.diff()
    vol_20 = ret_spread.rolling(window=20, min_periods=20).std()
    vol_mediana_250 = vol_20.rolling(window=250, min_periods=250).median()
    vol_ratio = vol_20 / vol_mediana_250

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_20"] = vol_20
    out["vol_mediana_250"] = vol_mediana_250
    out["vol_ratio"] = vol_ratio
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["umbral_stop"] = umbral_stop
    out["vol_max_ratio"] = vol_max_ratio

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, vol_max_ratio):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, vol_max_ratio)

    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    regimen_valido = vol_ratio <= vol_max_ratio
    datos_validos = z.notna() & vol_ratio.notna()

    entradas_largo = (z < -umbral_entrada) & regimen_valido & datos_validos
    entradas_corto = (z > umbral_entrada) & regimen_valido & datos_validos

    # Exclusividad mutua explícita: si ambas condiciones coincidieran, se anulan.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_por_reversion = (z.abs() < umbral_salida) & datos_validos
    salidas_por_stop = (z.abs() > umbral_stop) & datos_validos

    salidas_largo = salidas_por_reversion | salidas_por_stop
    salidas_corto = salidas_por_reversion | salidas_por_stop

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto