import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    # df_a = audusd, df_b = usdcad
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # x = log(audusd) + log(usdcad) = log(audusd/cadusd)
    x = log_a + log_b

    media = x.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = x.rolling(window=ventana, min_periods=ventana).std()

    z = (x - media) / desviacion

    # Filtro de régimen: evitar operar en compresión de volatilidad.
    # Se usa la mediana de las últimas 200 barras de la desviación típica
    # (ventana móvil, sin mirar al futuro).
    mediana_desv = desviacion.rolling(window=200, min_periods=ventana).median()

    out = pd.DataFrame(index=df_a.index)
    out["x"] = x
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["mediana_desv"] = mediana_desv
    out["desv_suficiente"] = desviacion > mediana_desv

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras)

    z = ind["z"]
    desv_ok = ind["desv_suficiente"].fillna(False)
    valid = z.notna() & desv_ok

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    valid_vals = valid.values

    for i in range(n):
        zi = z_vals[i]
        vi = valid_vals[i]

        if posicion == 0:
            if vi and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif vi and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if posicion == 1:
                salir_por_reversion = vi and abs(zi) < umbral_salida
                salir_por_tiempo = barras_en_posicion >= max_barras
                if salir_por_reversion or salir_por_tiempo:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                salir_por_reversion = vi and abs(zi) < umbral_salida
                salir_por_tiempo = barras_en_posicion >= max_barras
                if salir_por_reversion or salir_por_tiempo:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto