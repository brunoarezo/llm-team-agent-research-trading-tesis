import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "salida_z": (0.1, 1.0, "float"),
    "deriva_max": (0.5, 3.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, salida_z, deriva_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    ventana_larga = 4 * ventana
    media_larga = spread.rolling(window=ventana_larga, min_periods=ventana_larga).mean()
    desv_larga = spread.rolling(window=ventana_larga, min_periods=ventana_larga).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    deriva = (media - media_larga).abs() / desv_larga.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["media_larga"] = media_larga
    out["desv_larga"] = desv_larga
    out["z"] = z
    out["deriva"] = deriva

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, salida_z, deriva_max, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, salida_z, deriva_max, hold_max)

    z = ind["z"]
    deriva = ind["deriva"]

    valido = z.notna() & deriva.notna()

    deriva_ok = valido & (deriva < deriva_max)

    entradas_largo_raw = valido & deriva_ok & (z < -umbral_z)
    entradas_corto_raw = valido & deriva_ok & (z > umbral_z)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values
    valido_vals = valido.values
    en_largo_vals = entradas_largo_raw.values
    en_corto_vals = entradas_corto_raw.values

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if not valido_vals[i]:
            if posicion != 0:
                barras_en_posicion += 1
                if barras_en_posicion >= hold_max:
                    if posicion == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            continue

        zi = z_vals[i]

        if posicion == 0:
            if en_largo_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif en_corto_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_z = abs(zi) < salida_z
            salir_por_hold = barras_en_posicion >= hold_max

            if posicion == 1 and (salir_por_z or salir_por_hold):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and (salir_por_z or salir_por_hold):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto