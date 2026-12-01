import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_in": (1.0, 3.0, "float"),
    "umbral_z_out": (0.1, 1.5, "float"),
    "umbral_z_stop": (2.5, 6.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _calcular_z(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z_in, umbral_z_out, umbral_z_stop, hold_max):
    spread, media, desv, z = _calcular_z(df_a, df_b, ventana)

    # Compresión previa: la desviación estándar del residuo (justo antes de
    # la barra actual, sin mirar la barra actual) comparada con la mediana
    # de esa misma serie de desviaciones en las ultimas ventana*4 barras.
    # Usamos shift(1) para que la condición de "compresión previa" se evalúe
    # con datos anteriores a la barra de la posible dislocación, evitando
    # cualquier fuga de información de la barra actual.
    desv_prev = desv.shift(1)
    mediana_desv = desv_prev.rolling(window=ventana * 4, min_periods=ventana * 4).median()
    comprimido = desv_prev < mediana_desv

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = spread
    df["media"] = media
    df["desv"] = desv
    df["z"] = z
    df["desv_prev"] = desv_prev
    df["mediana_desv"] = mediana_desv
    df["comprimido"] = comprimido
    return df


def generate_signals(df_a, df_b, ventana, umbral_z_in, umbral_z_out, umbral_z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_in, umbral_z_out, umbral_z_stop, hold_max)
    z = ind["z"]
    comprimido = ind["comprimido"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    comp_vals = comprimido.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zt = z_vals[i]
        comp = comp_vals[i]

        if np.isnan(zt):
            continue

        if posicion == 0:
            if comp and zt < -umbral_z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif comp and zt > umbral_z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False

            if abs(zt) < umbral_z_out:
                salir = True
            elif abs(zt) > umbral_z_stop:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto