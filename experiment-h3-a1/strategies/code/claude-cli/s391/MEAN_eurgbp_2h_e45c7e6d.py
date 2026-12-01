import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 110, "int"),
    "entrada_z": (1.2, 3.0, "float"),
    "atr_win": (8, 26, "int"),
    "compresion": (0.6, 1.1, "float"),
    "hold_max": (8, 36, "int"),
}


def indicators(df, ventana, entrada_z, atr_win, compresion, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media = close.rolling(ventana).mean()
    sd = close.rolling(ventana).std()
    z = (close - media) / sd.replace(0, np.nan)

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr_corto = tr.rolling(atr_win).mean()
    atr_largo = tr.rolling(atr_win * 4).mean()
    ratio_atr = atr_corto / atr_largo.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["sd"] = sd
    out["z"] = z
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["ratio_atr"] = ratio_atr
    return out


def generate_signals(df, ventana, entrada_z, atr_win, compresion, hold_max):
    ind = indicators(df, ventana, entrada_z, atr_win, compresion, hold_max)
    close = df["close"]

    z = ind["z"]
    ratio_atr = ind["ratio_atr"]
    media = ind["media"]

    cond_entrada = (z < -entrada_z) & (ratio_atr < compresion)
    cond_entrada = cond_entrada.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    bars_in_pos = 0

    close_vals = close.values
    media_vals = media.values
    entrada_vals = cond_entrada.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_pos:
            if entrada_vals[i]:
                entries_arr[i] = True
                in_pos = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            mean_val = media_vals[i]
            exit_cond = False
            if not math.isnan(mean_val) and close_vals[i] >= mean_val:
                exit_cond = True
            if bars_in_pos >= hold_max:
                exit_cond = True
            if exit_cond:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits