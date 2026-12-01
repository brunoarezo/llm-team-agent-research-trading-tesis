import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "barras_max": (10, 80, "int"),
    "umbral_ruptura": (3.0, 6.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max, umbral_ruptura):
    # df_a = ndx, df_b = sp500
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    hora_utc = spread.index.hour + spread.index.minute / 60.0
    en_sesion = (hora_utc >= 13.5) & (hora_utc < 20.0)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["en_sesion"] = en_sesion

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max, umbral_ruptura):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max, umbral_ruptura)
    z = ind["z"]
    en_sesion = ind["en_sesion"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    valido = z.notna()

    # Condiciones crudas de entrada (solo dentro de sesión y con z valido)
    cond_entrada_largo = valido & en_sesion & (z < -umbral_entrada)
    cond_entrada_corto = valido & en_sesion & (z > umbral_entrada)

    # Condiciones de salida por reversión o por ruptura estructural (pueden operar fuera de sesión)
    cond_salida_reversion = valido & (z.abs() < umbral_salida)
    cond_salida_ruptura = valido & (z.abs() > umbral_ruptura)

    z_vals = z.to_numpy()
    en_sesion_vals = en_sesion.to_numpy()
    valido_vals = valido.to_numpy()

    entradas_largo_v = np.zeros(n, dtype=bool)
    salidas_largo_v = np.zeros(n, dtype=bool)
    entradas_corto_v = np.zeros(n, dtype=bool)
    salidas_corto_v = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if en_sesion_vals[i]:
                if zi < -umbral_entrada:
                    entradas_largo_v[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > umbral_entrada:
                    entradas_corto_v[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = (abs(zi) < umbral_salida) or (barras_en_pos >= barras_max) or (abs(zi) > umbral_ruptura)
            if salir:
                if posicion == 1:
                    salidas_largo_v[i] = True
                else:
                    salidas_corto_v[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_v, index=z.index)
    salidas_largo = pd.Series(salidas_largo_v, index=z.index)
    entradas_corto = pd.Series(entradas_corto_v, index=z.index)
    salidas_corto = pd.Series(salidas_corto_v, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto