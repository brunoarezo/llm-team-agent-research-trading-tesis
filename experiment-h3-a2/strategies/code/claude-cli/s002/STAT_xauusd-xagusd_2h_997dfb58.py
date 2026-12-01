import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (40, 150, "int"),
    "umbral_entrada": (1.2, 2.6, "float"),
    "umbral_salida": (0.15, 0.6, "float"),
    "umbral_actividad": (1.1, 2.2, "float"),
    "barras_max": (20, 70, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_actividad, barras_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    vol_b = df_b["volume"]
    media_vol_b = vol_b.rolling(window=ventana, min_periods=ventana).mean()
    actividad = vol_b / media_vol_b

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["actividad"] = actividad
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_actividad, barras_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_actividad, barras_max)
    z = ind["z"]
    actividad = ind["actividad"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna() & actividad.notna()

    cond_entrada_largo = valido & (z < -umbral_entrada) & (actividad > umbral_actividad)
    cond_entrada_corto = valido & (z > umbral_entrada) & (actividad > umbral_actividad)
    cond_salida_z = valido & (z.abs() < umbral_salida)
    cond_stop_z = valido & (z.abs() > 3.5)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    act_vals = actividad.values
    valido_vals = valido.values

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]
        ai = act_vals[i]

        if posicion == 0:
            if zi < -umbral_entrada and ai > umbral_actividad:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_entrada and ai > umbral_actividad:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            debe_salir = (abs(zi) < umbral_salida) or (abs(zi) > 3.5) or (barras_en_pos >= barras_max)
            if debe_salir:
                if posicion == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto