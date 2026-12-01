import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "barras_max": (10, 100, "int"),
    "umbral_z_stop": (3.0, 6.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, barras_max, umbral_z_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["umbral_z_entrada"] = umbral_z_entrada
    out["umbral_z_salida"] = umbral_z_salida
    out["umbral_z_stop"] = umbral_z_stop

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, barras_max, umbral_z_stop):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, barras_max, umbral_z_stop)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            # sin dato válido: no se puede evaluar entrada/salida esta barra
            if estado != 0:
                barras_en_pos += 1
            continue

        if estado == 0:
            if zi < -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > umbral_z_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            salir = (zi >= -umbral_z_salida) or (zi <= -umbral_z_stop) or (barras_en_pos >= barras_max)
            if salir:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            salir = (zi <= umbral_z_salida) or (zi >= umbral_z_stop) or (barras_en_pos >= barras_max)
            if salir:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto