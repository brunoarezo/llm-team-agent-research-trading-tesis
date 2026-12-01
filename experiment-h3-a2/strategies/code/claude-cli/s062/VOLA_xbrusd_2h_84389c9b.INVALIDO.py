import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_corto": (5, 30, "int"),
    "n_largo": (20, 80, "int"),
    "r_ent": (1.1, 2.5, "float"),
    "r_sal": (0.5, 1.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_corto, n_largo, r_ent, r_sal, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))

    rv_corto = log_ret.rolling(n_corto).std()
    rv_largo = log_ret.rolling(n_largo).std()
    ratio = rv_corto / rv_largo

    rng = high - low
    rng_mean_corto = rng.rolling(n_corto).mean()
    low_min_corto = low.rolling(n_corto).min()

    out = pd.DataFrame(index=df.index)
    out["rv_corto"] = rv_corto
    out["rv_largo"] = rv_largo
    out["ratio"] = ratio
    out["range"] = rng
    out["range_mean_corto"] = rng_mean_corto
    out["low_min_corto"] = low_min_corto
    return out


def generate_signals(df, n_corto, n_largo, r_ent, r_sal, hold_max):
    ind = indicators(df, n_corto, n_largo, r_ent, r_sal, hold_max)

    ratio = ind["ratio"]
    rng = ind["range"]
    rng_mean_corto = ind["range_mean_corto"]
    low_min_corto = ind["low_min_corto"]
    close = df["close"]

    # "barra anterior ya cerrada" respecto a la barra de compresion evaluada
    ratio_prev = ratio.shift(1)
    # media de rango de las n_corto barras previas, SIN incluir la barra
    # actual, para que la propia barra de compresion no distorsione su
    # referencia (evita la contradiccion que impedia disparar la senal)
    rng_mean_prev = rng_mean_corto.shift(1)

    cond_expansion = ratio_prev >= r_ent
    cond_compresion = rng < rng_mean_prev
    cond_no_nuevo_minimo = close > low_min_corto

    raw_entry = (cond_expansion & cond_compresion & cond_no_nuevo_minimo).fillna(False)
    raw_exit_vol = (ratio <= r_sal).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_vals = raw_entry.to_numpy()
    raw_exit_vals = raw_exit_vol.to_numpy()

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if raw_exit_vals[i] or bars_in_position >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits