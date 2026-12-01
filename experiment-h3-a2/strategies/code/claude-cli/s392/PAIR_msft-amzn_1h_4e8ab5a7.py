import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "ventana_signo": (3, 30, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, ventana_signo, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desvio = spread.rolling(window=ventana_z, min_periods=ventana_z).std()

    z = (spread - media) / desvio.replace(0, np.nan)

    ret_a = log_a - log_a.shift(ventana_signo)
    ret_b = log_b - log_b.shift(ventana_signo)

    mismo_signo = (np.sign(ret_a) == np.sign(ret_b)) & (ret_a != 0) & (ret_b != 0)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["mismo_signo"] = mismo_signo

    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, ventana_signo, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, ventana_signo, hold_max)
    z = ind["z"]
    mismo_signo = ind["mismo_signo"]

    valido = z.notna() & mismo_signo

    entradas_largo = valido & (z < -umbral_z)
    entradas_corto = valido & (z > umbral_z)

    # Garantizar exclusividad (por construcción ya lo son, pero se refuerza)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salida_z = z.abs() < umbral_salida
    salidas_largo = salida_z.fillna(False).copy()
    salidas_corto = salida_z.fillna(False).copy()

    salidas_largo = salidas_largo & z.notna()
    salidas_corto = salidas_corto & z.notna()

    n = len(df_a)
    idx = df_a.index

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_largo_arr = salidas_largo.to_numpy()
    salidas_corto_arr = salidas_corto.to_numpy()

    out_entradas_largo = np.zeros(n, dtype=bool)
    out_salidas_largo = np.zeros(n, dtype=bool)
    out_entradas_corto = np.zeros(n, dtype=bool)
    out_salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo, -1 = corto
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if salidas_largo_arr[i] or barras_en_pos >= hold_max:
                out_salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salidas_corto_arr[i] or barras_en_pos >= hold_max:
                out_salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entradas_largo_arr[i]:
                out_entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                out_entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo_f = pd.Series(out_entradas_largo, index=idx)
    salidas_largo_f = pd.Series(out_salidas_largo, index=idx)
    entradas_corto_f = pd.Series(out_entradas_corto, index=idx)
    salidas_corto_f = pd.Series(out_salidas_corto, index=idx)

    return entradas_largo_f, salidas_largo_f, entradas_corto_f, salidas_corto_f