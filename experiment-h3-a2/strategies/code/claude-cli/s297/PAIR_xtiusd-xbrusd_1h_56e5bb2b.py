import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "hold_max": (5, 48, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    media_movil = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    std_movil = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z_score = (log_ratio - media_movil) / std_movil

    # Percentil móvil de la desviación típica sobre sus últimas 500 barras
    # (usa solo información pasada, ventana expansiva acotada a 500 barras)
    percentil_std = std_movil.rolling(window=500, min_periods=ventana).rank(pct=True)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media_movil": media_movil,
            "std_movil": std_movil,
            "z_score": z_score,
            "percentil_std": percentil_std,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)

    z = ind["z_score"]
    percentil_std = ind["percentil_std"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Régimen válido: desviación típica móvil NO está en el decil superior
    # de sus últimas 500 barras (percentil < 0.9)
    regimen_valido = percentil_std < 0.9

    z_vals = z.to_numpy()
    regimen_vals = regimen_valido.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        valido = regimen_vals[i]

        if math.isnan(zi) or not bool(valido):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if zi < -umbral_entrada:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_entrada:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if (zi > -umbral_salida) or (barras_en_pos >= hold_max) or (zi < -umbral_stop):
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if (zi < umbral_salida) or (barras_en_pos >= hold_max) or (zi > umbral_stop):
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto