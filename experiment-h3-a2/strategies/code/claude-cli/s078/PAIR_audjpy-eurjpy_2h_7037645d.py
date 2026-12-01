import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "max_pendiente": (0.005, 0.2, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, z_n, z_entrada, z_salida, max_pendiente, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(z_n).mean()
    desv = spread.rolling(z_n).std()

    z = (spread - media) / desv

    pendiente = media.diff() / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["pendiente"] = pendiente
    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, max_pendiente, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, max_pendiente, hold_max)
    z = ind["z"]
    pendiente = ind["pendiente"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    pend_vals = pendiente.to_numpy()

    condicion_largo = (z_vals < -z_entrada) & (np.abs(pend_vals) < max_pendiente)
    condicion_corto = (z_vals > z_entrada) & (np.abs(pend_vals) < max_pendiente)
    condicion_salida = np.abs(z_vals) < z_salida

    valid = ~np.isnan(z_vals) & ~np.isnan(pend_vals)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            continue

        if posicion == 1:
            barras_en_pos += 1
            if condicion_salida[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if condicion_salida[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if condicion_largo[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif condicion_corto[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto