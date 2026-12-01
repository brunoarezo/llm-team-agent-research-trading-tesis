import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (100, 500, "int"),
    "umbral_z": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _log_spread(df_a, df_b):
    close_a, close_b = df_a["close"].astype(float).align(
        df_b["close"].astype(float), join="inner"
    )
    spread = np.log(close_a) - np.log(close_b)
    return spread


def indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max):
    spread = _log_spread(df_a, df_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / sigma

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "sigma": sigma,
            "z": z,
        }
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max)
    idx = ind.index
    n = len(idx)

    # Copia explícita a un array normal: evita tocar vistas/arrays de solo
    # lectura de pandas y elimina el error "assignment destination is read-only".
    z_vals = np.array(ind["z"].tolist(), dtype=float)

    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_trade = 0
    z_prev = float("nan")

    for i in range(n):
        z_i = z_vals[i]

        if math.isnan(z_i):
            z_prev = z_i
            continue

        hay_z_prev = not math.isnan(z_prev)

        if posicion == 0:
            cruce_abajo = hay_z_prev and (z_i < -umbral_z) and (z_prev >= -umbral_z)
            cruce_arriba = hay_z_prev and (z_i > umbral_z) and (z_prev <= umbral_z)

            if cruce_abajo:
                entradas_largo[i] = True
                posicion = 1
                barras_en_trade = 0
            elif cruce_arriba:
                entradas_corto[i] = True
                posicion = -1
                barras_en_trade = 0

        elif posicion == 1:
            barras_en_trade += 1
            if (abs(z_i) < z_salida) or (barras_en_trade >= hold_max):
                salidas_largo[i] = True
                posicion = 0
                barras_en_trade = 0

        elif posicion == -1:
            barras_en_trade += 1
            if (abs(z_i) < z_salida) or (barras_en_trade >= hold_max):
                salidas_corto[i] = True
                posicion = 0
                barras_en_trade = 0

        z_prev = z_i

    entradas_largo = pd.Series(entradas_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto