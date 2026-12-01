import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sd = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / sd
    return spread, media, sd, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    spread, media, sd, z = _spread_stats(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_larga"] = media
    out["sd_larga"] = sd
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    _, _, _, z = _spread_stats(df_a, df_b, ventana)

    n = len(z)
    z_vals = z.to_numpy(copy=True)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0
    z_prev = float("nan")

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            z_prev = zi
            continue

        prev_valido = not math.isnan(z_prev)
        cruzo_abajo = prev_valido and (z_prev >= -umbral_entrada) and (zi < -umbral_entrada)
        cruzo_arriba = prev_valido and (z_prev <= umbral_entrada) and (zi > umbral_entrada)

        if posicion == 0:
            if cruzo_abajo:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cruzo_arriba:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if (abs(zi) < umbral_salida) or (barras_en_posicion >= hold_max):
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if (abs(zi) < umbral_salida) or (barras_en_posicion >= hold_max):
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

        z_prev = zi

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx, dtype=bool),
        pd.Series(salidas_largo, index=idx, dtype=bool),
        pd.Series(entradas_corto, index=idx, dtype=bool),
        pd.Series(salidas_corto, index=idx, dtype=bool),
    )