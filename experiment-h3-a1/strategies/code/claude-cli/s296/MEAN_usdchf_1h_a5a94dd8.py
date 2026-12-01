import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (3, 15, "int"),
    "percentil": (55.0, 90.0, "float"),
    "win": (10, 60, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, k, percentil, win, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret_k = close / close.shift(k) - 1
    abs_ret_k = ret_k.abs()

    # umbral dinámico: percentil de |ret_k| calculado solo con pasado (ventana rodante de 500 barras previas)
    umbral = abs_ret_k.shift(1).rolling(window=500, min_periods=50).quantile(percentil / 100.0)

    # actividad reciente (últimas k barras) vs actividad previa (win barras antes del tramo)
    vol_recent = volume.rolling(window=k).mean()
    vol_prior = volume.shift(k).rolling(window=win).mean()

    # rango de la última barra del tramo y posición del cierre dentro de ese rango
    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    # máximo del tramo de caída (últimas k barras, incluyendo la actual)
    tramo_max = high.rolling(window=k).max()

    out = pd.DataFrame(index=df.index)
    out["ret_k"] = ret_k
    out["abs_ret_k"] = abs_ret_k
    out["umbral_dinamico"] = umbral
    out["vol_recent"] = vol_recent
    out["vol_prior"] = vol_prior
    out["close_pos"] = close_pos
    out["tramo_max"] = tramo_max
    return out


def generate_signals(df, k, percentil, win, hold_max):
    ind = indicators(df, k, percentil, win, hold_max)

    condA = ind["ret_k"] < -ind["umbral_dinamico"]
    condB = ind["vol_recent"] < ind["vol_prior"]
    condC = ind["close_pos"] > 0.5

    entries = (condA & condB & condC).fillna(False)

    close = df["close"]
    n = len(df)
    entries_arr = entries.to_numpy()
    tramo_max_arr = ind["tramo_max"].to_numpy()
    close_arr = close.to_numpy()

    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target = np.nan

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                target = tramo_max_arr[i]
        else:
            bars_held = i - entry_idx
            if (not np.isnan(target) and close_arr[i] > target) or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                entry_idx = -1
                target = np.nan

    exits = pd.Series(exits, index=df.index)

    return entries, exits