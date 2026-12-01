import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "vol_min": (0.0001, 0.01, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_min, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z_score = (spread - media) / desviacion.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z_score"] = z_score
    out["vol_min"] = vol_min

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_min, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_min, hold_max)

    z = ind["z_score"]
    desviacion = ind["desviacion"]

    vol_ok = desviacion > vol_min
    z_valid = z.notna()

    cond_barato = (z < -umbral_z_entrada) & vol_ok & z_valid
    cond_caro = (z > umbral_z_entrada) & vol_ok & z_valid

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    cond_barato_vals = cond_barato.values
    cond_caro_vals = cond_caro.values
    z_valid_vals = z_valid.values

    for i in range(n):
        zi = z_vals[i]
        zi_valid = z_valid_vals[i]

        if posicion == 0:
            if cond_barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cond_caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            salir_por_reversion = zi_valid and (zi >= -umbral_z_salida)
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            salir_por_reversion = zi_valid and (zi <= umbral_z_salida)
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto