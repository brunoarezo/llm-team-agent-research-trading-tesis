import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 120, "int"),        # ventana de la media/desviación móvil del log-ratio
    "umbral_z": (1.0, 3.0, "float"),    # |z| a partir del cual el spread se considera desalineado
    "umbral_salida": (0.0, 1.5, "float"),  # |z| por debajo del cual se considera que el spread ha revertido
    "hold_max": (10, 200, "int"),       # barras máximas en posición antes de forzar el cierre
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    # df_a = xauusd, df_b = xagusd
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ratio = log_a - log_b
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    sigma = ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (ratio - media) / sigma

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media_ratio"] = media
    out["sigma_ratio"] = sigma
    out["z"] = z
    out["umbral_z_sup"] = umbral_z
    out["umbral_z_inf"] = -umbral_z
    out["umbral_salida"] = umbral_salida
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max)
    z = ind["z"]
    idx = df_a.index
    n = len(idx)

    z_vals = z.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if state == 0:
            if zi <= -umbral_z:
                entradas_largo[i] = True
                state = 1
                bars_held = 0
            elif zi >= umbral_z:
                entradas_corto[i] = True
                state = -1
                bars_held = 0

        elif state == 1:
            bars_held += 1
            if abs(zi) <= umbral_salida or bars_held >= hold_max:
                salidas_largo[i] = True
                state = 0
                bars_held = 0

        elif state == -1:
            bars_held += 1
            if abs(zi) <= umbral_salida or bars_held >= hold_max:
                salidas_corto[i] = True
                state = 0
                bars_held = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto