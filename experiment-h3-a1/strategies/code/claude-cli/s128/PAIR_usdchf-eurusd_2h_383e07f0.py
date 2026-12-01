import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "drift_max": (0.5, 4.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _compute_core(df_a, df_b, lookback, entry_z, exit_z, drift_max, hold_max):
    s = np.log(df_a["close"]) + np.log(df_b["close"])

    media = s.rolling(window=lookback, min_periods=lookback).mean()
    desviacion = s.rolling(window=lookback, min_periods=lookback).std(ddof=0)
    z = (s - media) / desviacion.replace(0, np.nan)

    media_larga = s.rolling(window=3 * lookback, min_periods=3 * lookback).mean()
    desviacion_larga = s.rolling(window=3 * lookback, min_periods=3 * lookback).std(ddof=0)
    drift = (media - media_larga) / desviacion_larga.replace(0, np.nan)

    return s, media, desviacion, z, media_larga, desviacion_larga, drift


def indicators(df_a, df_b, lookback, entry_z, exit_z, drift_max, hold_max):
    s, media, desviacion, z, media_larga, desviacion_larga, drift = _compute_core(
        df_a, df_b, lookback, entry_z, exit_z, drift_max, hold_max
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["media_larga"] = media_larga
    out["drift"] = drift
    out["no_tendencia"] = drift.abs() <= drift_max
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, drift_max, hold_max):
    s, media, desviacion, z, media_larga, desviacion_larga, drift = _compute_core(
        df_a, df_b, lookback, entry_z, exit_z, drift_max, hold_max
    )

    valido = z.notna() & drift.notna()
    no_tendencia = drift.abs() <= drift_max

    barato = (z < -entry_z) & no_tendencia & valido
    caro = (z > entry_z) & no_tendencia & valido
    cerca = (z.abs() < exit_z) & valido

    n = len(s)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    barato_arr = barato.to_numpy()
    caro_arr = caro.to_numpy()
    cerca_arr = cerca.to_numpy()

    idx = df_a.index

    for i in range(n):
        if posicion == 0:
            if barato_arr[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif caro_arr[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_reversion = cerca_arr[i]
            salir_por_tiempo = barras_en_posicion >= hold_max

            if posicion == 1 and (salir_por_reversion or salir_por_tiempo):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and (salir_por_reversion or salir_por_tiempo):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto