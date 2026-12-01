import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ratio = df_a["close"] / df_b["close"]
    log_ratio = np.log(ratio)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (log_ratio - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    # Señales crudas de disparo (primer cruce de umbral de entrada)
    cruce_barato = (z < -umbral_entrada) & (z_prev >= -umbral_entrada)
    cruce_caro = (z > umbral_entrada) & (z_prev <= umbral_entrada)

    z_vals = z.values
    cruce_barato_vals = cruce_barato.values
    cruce_caro_vals = cruce_caro.values

    entradas_largo_vals = entradas_largo.values.copy()
    salidas_largo_vals = salidas_largo.values.copy()
    entradas_corto_vals = entradas_corto.values.copy()
    salidas_corto_vals = salidas_corto.values.copy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)

        if posicion == 0:
            if valido and cruce_barato_vals[i]:
                entradas_largo_vals[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif valido and cruce_caro_vals[i]:
                entradas_corto_vals[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False
            if valido:
                if abs(zi) < umbral_salida:
                    salir = True
                elif abs(zi) > umbral_stop:
                    salir = True
            if barras_en_posicion >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo_vals[i] = True
                else:
                    salidas_corto_vals[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_vals, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_vals, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_vals, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto