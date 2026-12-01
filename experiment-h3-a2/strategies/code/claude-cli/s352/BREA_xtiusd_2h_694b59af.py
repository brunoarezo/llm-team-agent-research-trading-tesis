import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_canal": (40, 150, "int"),
    "s_canal": (10, 40, "int"),
    "v_mult": (1.0, 2.0, "float"),
    "hold_max": (20, 120, "int"),
}


def indicators(df, n_canal, s_canal, v_mult, hold_max):
    canal_max = df["high"].rolling(n_canal).max().shift(1)
    canal_min_corto = df["low"].rolling(s_canal).min().shift(1)
    vol_media = df["volume"].rolling(n_canal).mean().shift(1)
    vol_ratio = df["volume"] / vol_media

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min_corto"] = canal_min_corto
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, n_canal, s_canal, v_mult, hold_max):
    ind = indicators(df, n_canal, s_canal, v_mult, hold_max)

    breakout = df["close"] > ind["canal_max"]
    vol_confirm = ind["vol_ratio"] > v_mult
    entries_raw = (breakout & vol_confirm).fillna(False)

    exit_canal = (df["close"] < ind["canal_min_corto"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_pos = 0
    entries_raw_vals = entries_raw.values
    exit_canal_vals = exit_canal.values

    for i in range(n):
        if not in_pos:
            if entries_raw_vals[i]:
                entries[i] = True
                in_pos = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exit_canal_vals[i] or bars_in_pos >= hold_max:
                exits[i] = True
                in_pos = False
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits