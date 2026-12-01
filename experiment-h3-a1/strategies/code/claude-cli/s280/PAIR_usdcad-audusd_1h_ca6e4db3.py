import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 60, "int"),
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, lookback, z_n, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Precios normalizados: cada serie dividida por su propio valor de hace
    # `lookback` barras (solo usa información pasada, shift positivo).
    norm_a = close_a / close_a.shift(lookback)
    norm_b = close_b / close_b.shift(lookback)

    ratio = norm_a / norm_b

    ratio_mean = ratio.rolling(window=z_n).mean()
    ratio_std = ratio.rolling(window=z_n).std()

    zscore = (ratio - ratio_mean) / ratio_std

    out = pd.DataFrame(index=df_a.index)
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["ratio"] = ratio
    out["ratio_mean"] = ratio_mean
    out["ratio_std"] = ratio_std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, lookback, z_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, lookback, z_n, z_in, z_out, hold_max)
    z = ind["zscore"]

    n = len(z)
    idx = z.index

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = None

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_in:
                entradas_largo[i] = True
                position = 1
                entry_bar = i
            elif zi > z_in:
                entradas_corto[i] = True
                position = -1
                entry_bar = i

        elif position == 1:
            bars_held = i - entry_bar
            if zi >= -z_out or bars_held >= hold_max:
                salidas_largo[i] = True
                position = 0
                entry_bar = None

        elif position == -1:
            bars_held = i - entry_bar
            if zi <= z_out or bars_held >= hold_max:
                salidas_corto[i] = True
                position = 0
                entry_bar = None

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto