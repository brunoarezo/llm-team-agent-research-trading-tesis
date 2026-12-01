import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "vol_lookback": (10, 80, "int"),
    "vol_percentil": (0.5, 0.9, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_lookback, vol_percentil):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    ret_a = log_a.diff()
    vol_oro = ret_a.rolling(window=vol_lookback, min_periods=vol_lookback).std()

    # Percentil expansivo de la volatilidad del oro, usando solo información
    # disponible hasta la barra actual (sin mirar al futuro).
    vol_umbral = vol_oro.expanding(min_periods=vol_lookback).quantile(vol_percentil)

    regimen_shock = vol_oro > vol_umbral

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_oro"] = vol_oro
    out["vol_umbral"] = vol_umbral
    out["regimen_shock"] = regimen_shock
    out["umbral_z_pos"] = umbral_z
    out["umbral_z_neg"] = -umbral_z
    out["umbral_salida"] = umbral_salida

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, vol_lookback, vol_percentil):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_lookback, vol_percentil)

    z = ind["z"]
    regimen_shock = ind["regimen_shock"]

    valido = z.notna() & regimen_shock.notna()

    entradas_largo = valido & regimen_shock & (z < -umbral_z)
    entradas_corto = valido & regimen_shock & (z > umbral_z)

    # Las salidas no requieren el filtro de régimen: una vez dentro, se cierra
    # por reversión del z-score independientemente de si el shock persiste.
    salidas_largo = z.notna() & (z > -umbral_salida)
    salidas_corto = z.notna() & (z < umbral_salida)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Garantizar exclusividad mutua entre entrada larga y corta en la misma barra
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto