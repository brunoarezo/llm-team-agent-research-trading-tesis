import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    # df_a = audjpy, df_b = audusd (ver generate_signals para el orden real)
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(ventana).mean()
    desv = ratio.rolling(ventana).std()
    z = (ratio - media) / desv

    desv_mediana = desv.rolling(200).median()
    vol_activa = desv > desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana_200"] = desv_mediana
    out["vol_activa"] = vol_activa
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    # Convención: A = audjpy, B = audusd
    # ratio = audjpy / audusd. z > umbral_entrada => ratio caro respecto a
    # su media reciente => audjpy sobrevalorado frente a audusd => spread
    # "barato" en la idea original (largo audusd / corto audjpy).
    # Definimos "largo del spread" = largo A (audjpy) / corto B (audusd),
    # que corresponde a z < -umbral_entrada (ratio barato).
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)

    z = ind["z"]
    vol_activa = ind["vol_activa"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    vol_vals = vol_activa.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi) or not vi:
            # sin datos suficientes o régimen de baja volatilidad: no operar,
            # pero si ya hay posición abierta, seguimos gestionando salidas
            # por tiempo/umbral con el último z válido si existe.
            if posicion != 0:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if posicion == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            continue

        if posicion == 0:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_reversion = abs(zi) < umbral_salida
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto