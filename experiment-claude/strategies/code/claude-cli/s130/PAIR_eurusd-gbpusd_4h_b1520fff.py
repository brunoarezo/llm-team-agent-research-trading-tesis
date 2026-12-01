import pandas as pd
import numpy as np
import math

# Estrategia de reversion a la media del spread eurusd/gbpusd (par de dos patas)
# Señal basada en el z-score del log-cociente eurusd/gbpusd.

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # ventana para media y desviacion del log-cociente
    "z_entrada": (1.0, 3.0, "float"), # umbral de z-score para abrir posicion
    "z_salida": (0.0, 1.0, "float"),  # umbral (cerca de cero) para cerrar por reversion
    "hold_max": (5, 60, "int"),       # maximo de barras en posicion antes de forzar salida
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"].reindex(close_a.index).ffill()

    log_ratio = np.log(close_a / close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    zscore = (log_ratio - media) / desviacion
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
        },
        index=close_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    zscore = ind["zscore"]
    index = zscore.index

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_values = zscore.values

    for i in range(len(index)):
        z = z_values[i]
        if np.isnan(z):
            continue

        if posicion == 0:
            if z <= -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif z >= z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if z >= -z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if z <= z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto