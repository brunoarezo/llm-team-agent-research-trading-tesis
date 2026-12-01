import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    # s = log(eurusd) + log(usdchf) ~ log(eurchf) (residuo anclado por el SNB)
    spread = np.log(close_a) + np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    std = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / std

    return idx, spread, media, std, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    idx, spread, media, std, z = _spread_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    idx, spread, media, std, z = _spread_zscore(df_a, df_b, ventana)
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        z_i = z_vals[i]

        if np.isnan(z_i):
            continue

        if state == 0:
            if z_i < -umbral_entrada:
                entradas_largo[i] = True
                state = 1
                bars_in_pos = 0
            elif z_i > umbral_entrada:
                entradas_corto[i] = True
                state = -1
                bars_in_pos = 0

        elif state == 1:
            bars_in_pos += 1
            if abs(z_i) < umbral_salida or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                state = 0
                bars_in_pos = 0

        elif state == -1:
            bars_in_pos += 1
            if abs(z_i) < umbral_salida or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                state = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto