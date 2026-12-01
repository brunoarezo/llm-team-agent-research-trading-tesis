import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    # df_a = usdcad, df_b = audusd
    close_a = df_a["close"]
    close_b = df_b["close"]

    inv_a = 1.0 / close_a
    log_inv_a = np.log(inv_a)
    log_b = np.log(close_b)

    spread = log_inv_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    media_prev = media.shift(1)
    desv_prev = desv.shift(1)
    spread_prev = spread.shift(1)

    z = (spread_prev - media_prev) / desv_prev
    z = z.replace([np.inf, -np.inf], np.nan)

    z_anterior = z.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_anterior"] = z_anterior

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    z = ind["z"]
    z_prev = ind["z_anterior"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    z_prev_vals = z_prev.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_posicion = 0

    for i in range(n):
        zv = z_vals[i]
        zpv = z_prev_vals[i]

        if np.isnan(zv):
            # sin datos suficientes: no se opera esta barra
            if posicion != 0:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            # cruce inicial del umbral inferior (primer cruce, no reentrada continua)
            cruce_largo = (zv < -z_entrada) and (
                np.isnan(zpv) or not (zpv < -z_entrada)
            )
            cruce_corto = (zv > z_entrada) and (
                np.isnan(zpv) or not (zpv > z_entrada)
            )

            if cruce_largo and not cruce_corto:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 1
            elif cruce_corto and not cruce_largo:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 1
            # si por algun motivo ambos fueran true simultaneamente (no deberia
            # pasar dado que z_entrada > 0), no se abre ninguna posicion
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zv) < z_salida or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zv) < z_salida or barras_en_posicion >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto