import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "salida_z": (0.1, 0.6, "float"),
    "hold_max": (5, 60, "int"),
    "stop_z": (1.3, 3.0, "float"),
}


def _log_ratio(df_a, df_b):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)
    ratio = close_a / close_b
    ratio_norm = ratio / ratio.iloc[0]
    return np.log(ratio_norm)


def indicators(df_a, df_b, ventana, umbral_z, salida_z, hold_max, stop_z):
    log_ratio = _log_ratio(df_a, df_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    # Todo calculado hasta la barra previa: se desplaza una posición.
    media_prev = media.shift(1)
    desv_prev = desv.shift(1)
    log_ratio_prev = log_ratio.shift(1)

    z = (log_ratio_prev - media_prev) / desv_prev
    z = z.replace([np.inf, -np.inf], np.nan)

    desv_mediana = desv_prev.rolling(window=500, min_periods=1).median()
    filtro_volatilidad = desv_prev > desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["filtro_volatilidad"] = filtro_volatilidad
    out["umbral_z"] = umbral_z
    out["salida_z"] = salida_z
    out["stop_z"] = stop_z * umbral_z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, salida_z, hold_max, stop_z):
    ind = indicators(df_a, df_b, ventana, umbral_z, salida_z, hold_max, stop_z)
    z = ind["z"]
    filtro = ind["filtro_volatilidad"].fillna(False)
    stop_umbral = stop_z * umbral_z

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    filtro_vals = filtro.to_numpy()

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if fi and zi <= -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif fi and zi >= umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            salir_reversion = abs(zi) <= salida_z
            salir_tiempo = barras_en_posicion >= hold_max
            salir_stop = zi <= -stop_umbral
            if salir_reversion or salir_tiempo or salir_stop:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            salir_reversion = abs(zi) <= salida_z
            salir_tiempo = barras_en_posicion >= hold_max
            salir_stop = zi >= stop_umbral
            if salir_reversion or salir_tiempo or salir_stop:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto