import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "amplitud_min": (0.0, 0.05, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, amplitud_min, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_ratio = np.log(close_a / close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    std = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    residuo = log_ratio - media
    z = residuo / std
    amplitud = residuo.abs()

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["std"] = std
    out["residuo"] = residuo
    out["z"] = z
    out["amplitud"] = amplitud
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, amplitud_min, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, amplitud_min, hold_max)

    # Copiamos a arrays numpy de solo LECTURA para el bucle; las señales se
    # construyen en listas nuevas de Python, nunca escribiendo sobre arrays
    # provenientes de pandas (eso evita el error de "read-only").
    z_vals = ind["z"].to_numpy()
    amp_vals = ind["amplitud"].to_numpy()
    n = len(df_a.index)

    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        ai = amp_vals[i]
        valido = not (math.isnan(zi) or math.isnan(ai))

        if posicion == 0:
            if valido and zi <= -z_entry and ai >= amplitud_min:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif valido and zi >= z_entry and ai >= amplitud_min:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if (valido and abs(zi) <= z_exit) or barras_en_posicion >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if (valido and abs(zi) <= z_exit) or barras_en_posicion >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    idx = df_a.index
    entradas_largo = pd.Series(entradas_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto