import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    cruce_bajista = (z < -umbral_entrada) & (z_prev >= -umbral_entrada)
    cruce_alcista = (z > umbral_entrada) & (z_prev <= umbral_entrada)

    valido = z.notna() & z_prev.notna()
    cruce_bajista = cruce_bajista & valido
    cruce_alcista = cruce_alcista & valido

    z_vals = z.values
    cruce_bajista_vals = cruce_bajista.values
    cruce_alcista_vals = cruce_alcista.values

    entradas_largo_vals = np.zeros(n, dtype=bool)
    salidas_largo_vals = np.zeros(n, dtype=bool)
    entradas_corto_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if posicion == 0:
            if cruce_bajista_vals[i]:
                posicion = 1
                barras_en_pos = 0
                entradas_largo_vals[i] = True
            elif cruce_alcista_vals[i]:
                posicion = -1
                barras_en_pos = 0
                entradas_corto_vals[i] = True
        else:
            barras_en_pos += 1
            salir = False
            if not np.isnan(zi) and abs(zi) < umbral_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo_vals[i] = True
                else:
                    salidas_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_vals, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_vals, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_vals, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto