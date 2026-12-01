import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (s - media) / desviacion

    desviacion_mediana = desviacion.rolling(window=250, min_periods=250).median()
    desviacion_suficiente = desviacion > desviacion_mediana

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["desviacion_mediana"] = desviacion_mediana
    out["desviacion_suficiente"] = desviacion_suficiente
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    desviacion_suficiente = ind["desviacion_suficiente"].fillna(False)

    valido = z.notna() & desviacion_suficiente

    bruto_entrada_largo = valido & (z < -umbral_entrada)
    bruto_entrada_corto = valido & (z > umbral_entrada)
    condicion_salida = z.abs() < umbral_salida

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    entrada_largo_vals = bruto_entrada_largo.values
    entrada_corto_vals = bruto_entrada_corto.values
    salida_vals = condicion_salida.values

    for i in range(n):
        if posicion == 0:
            if entrada_largo_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif entrada_corto_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if salida_vals[i] or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if salida_vals[i] or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto