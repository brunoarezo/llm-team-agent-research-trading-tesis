import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_larga": (150, 700, "int"),
    "umbral_z_entrada": (1.2, 3.2, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (20, 200, "int"),
}


def indicators(df_a, df_b, ventana_larga, umbral_z_entrada, umbral_z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana_larga, min_periods=ventana_larga).mean()
    desviacion = spread.rolling(window=ventana_larga, min_periods=ventana_larga).std()

    z = (spread - media) / desviacion

    # Filtro de dispersión: solo operar cuando la desviación móvil está
    # por encima de su propia mediana histórica expansiva (amplitud
    # suficiente del residuo para cubrir costes de transacción).
    desviacion_mediana = desviacion.expanding(min_periods=ventana_larga).median()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["desviacion_mediana"] = desviacion_mediana
    out["filtro_dispersion"] = desviacion > desviacion_mediana

    return out


def generate_signals(df_a, df_b, ventana_larga, umbral_z_entrada, umbral_z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_larga, umbral_z_entrada, umbral_z_salida, hold_max)
    z = ind["z"]
    filtro = ind["filtro_dispersion"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna() & filtro.notna()

    z_vals = z.values
    filtro_vals = filtro.values
    valido_vals = valido.values

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    for i in range(n):
        if not valido_vals[i]:
            if posicion != 0:
                barras_en_posicion += 1
            continue

        zi = z_vals[i]
        fi = filtro_vals[i]

        if posicion == 0:
            if fi and zi < -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif fi and zi > umbral_z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto