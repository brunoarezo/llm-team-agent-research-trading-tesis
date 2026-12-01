import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "umbral_entrada": (1.2, 3.0, "float"),
    "umbral_salida": (0.2, 1.2, "float"),
    "hold_max": (10, 180, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    s = log_a - log_b

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (s - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=s.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = z

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["zscore"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            # sin dato valido: no se puede evaluar entrada/salida en esta barra
            if estado != 0:
                barras_en_posicion += 1
            continue

        if estado == 0:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_posicion = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_posicion = 0
        elif estado == 1:
            barras_en_posicion += 1
            if zi > -umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_posicion = 0
        elif estado == -1:
            barras_en_posicion += 1
            if zi < umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto