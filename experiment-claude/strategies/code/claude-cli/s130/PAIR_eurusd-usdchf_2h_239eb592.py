import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (5, 150, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a + log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / desviacion

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    z = ind["zscore"].to_numpy()
    idx = ind.index
    n = len(z)

    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    position = 0
    bars_in_pos = 0

    for i in range(1, n):
        z_prev = z[i - 1]
        z_now = z[i]

        if np.isnan(z_prev) or np.isnan(z_now):
            continue

        if position == 0:
            if z_prev >= -z_entrada and z_now < -z_entrada:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif z_prev <= z_entrada and z_now > z_entrada:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            cruce_salida = z_prev < -z_salida and z_now >= -z_salida
            tiempo_agotado = bars_in_pos >= hold_max
            if cruce_salida or tiempo_agotado:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            cruce_salida = z_prev > z_salida and z_now <= z_salida
            tiempo_agotado = bars_in_pos >= hold_max
            if cruce_salida or tiempo_agotado:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto