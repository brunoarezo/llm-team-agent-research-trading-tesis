import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (100, 400, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.2, "float"),
    "z_stop": (0.5, 3.5, "float"),
    "k_reset": (1, 15, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, k_reset):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    sigma_safe = sigma.replace(0, np.nan)
    zscore = (spread - media) / sigma_safe

    stop_level = z_entrada + z_stop
    salida_eff = min(z_salida, z_entrada)

    out = pd.DataFrame(index=close_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["zscore"] = zscore
    out["stop_level"] = stop_level
    out["salida_eff"] = salida_eff
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, k_reset):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, k_reset)
    z = ind["zscore"]
    stop_level = z_entrada + z_stop
    salida_eff = min(z_salida, z_entrada)

    idx = z.index
    n = len(idx)
    z_vals = z.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    band_streak = 0
    prev_z = np.nan

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            prev_z = zi
            continue

        if position == 0:
            valid_prev = not math.isnan(prev_z)
            cross_down = valid_prev and (prev_z > -z_entrada) and (zi <= -z_entrada) and (zi > -stop_level)
            cross_up = valid_prev and (prev_z < z_entrada) and (zi >= z_entrada) and (zi < stop_level)

            if cross_down and band_streak >= k_reset:
                entradas_largo[i] = True
                position = 1
                band_streak = 0
            elif cross_up and band_streak >= k_reset:
                entradas_corto[i] = True
                position = -1
                band_streak = 0
            else:
                if abs(zi) < z_entrada:
                    band_streak += 1
                else:
                    band_streak = 0

        elif position == 1:
            if (zi >= -salida_eff) or (zi <= -stop_level):
                salidas_largo[i] = True
                position = 0
                band_streak = 0

        elif position == -1:
            if (zi <= salida_eff) or (zi >= stop_level):
                salidas_corto[i] = True
                position = 0
                band_streak = 0

        prev_z = zi

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto