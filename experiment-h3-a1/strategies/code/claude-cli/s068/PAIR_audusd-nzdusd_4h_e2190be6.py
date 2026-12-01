import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ratio = log_a - log_b

    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Cruces de entrada (primer cruce del umbral)
    cruce_barato = (z < -z_entrada) & (z_prev >= -z_entrada)
    cruce_caro = (z > z_entrada) & (z_prev <= z_entrada)

    valid = z.notna() & z_prev.notna()
    cruce_barato = cruce_barato & valid
    cruce_caro = cruce_caro & valid

    z_vals = z.values
    cruce_barato_vals = cruce_barato.values
    cruce_caro_vals = cruce_caro.values

    entradas_largo_vals = np.zeros(n, dtype=bool)
    salidas_largo_vals = np.zeros(n, dtype=bool)
    entradas_corto_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if posicion == 0:
            if not math.isnan(zi):
                if cruce_barato_vals[i]:
                    entradas_largo_vals[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif cruce_caro_vals[i]:
                    entradas_corto_vals[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if not math.isnan(zi):
                if abs(zi) < z_salida:
                    salir = True
                elif abs(zi) > z_stop:
                    salir = True
            if barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo_vals[i] = True
                else:
                    salidas_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=idx)
    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    entradas_corto = pd.Series(entradas_corto_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto