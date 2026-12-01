import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    media = log_spread.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desv = log_spread.rolling(window=ventana, min_periods=ventana).std().shift(1)

    z = (log_spread - media) / desv

    # percentil bajo histórico de la desviación típica, calculado solo
    # con información hasta t-1 (expanding, no usa el futuro)
    desv_percentil_bajo = desv.expanding(min_periods=ventana).quantile(0.20)
    ventana_viva = desv > desv_percentil_bajo

    df = pd.DataFrame(index=df_a.index)
    df["log_spread"] = log_spread
    df["media"] = media
    df["desv"] = desv
    df["z"] = z
    df["desv_percentil_bajo"] = desv_percentil_bajo
    df["ventana_viva"] = ventana_viva
    return df


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max)
    z = ind["z"]
    viva = ind["ventana_viva"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valido = z.notna() & viva.fillna(False)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    valido_vals = valido.values

    for i in range(n):
        zi = z_vals[i]
        ok = valido_vals[i]

        if posicion == 0:
            if ok and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif ok and zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = False
            if ok and abs(zi) < z_salida:
                salir = True
            elif ok and zi < -z_stop:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if ok and abs(zi) < z_salida:
                salir = True
            elif ok and zi > z_stop:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto