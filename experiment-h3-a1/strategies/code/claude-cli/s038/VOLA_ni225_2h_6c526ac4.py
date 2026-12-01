import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_corta": (5, 20, "int"),
    "n_larga": (20, 80, "int"),
    "ratio_v": (0.4, 0.9, "float"),
    "n_conf": (2, 15, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_corta, n_larga, ratio_v, n_conf, hold_max):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    vol_corta = log_ret.rolling(n_corta).std()
    vol_larga = log_ret.rolling(n_larga).std()

    vol_ratio = vol_corta / vol_larga

    contraccion = vol_ratio < ratio_v
    contraccion_confirmada = (
        contraccion.rolling(n_conf).sum() >= n_conf
    )

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol_corta"] = vol_corta
    out["vol_larga"] = vol_larga
    out["vol_ratio"] = vol_ratio
    out["contraccion"] = contraccion.astype(float)
    out["contraccion_confirmada"] = contraccion_confirmada.astype(float)

    return out


def generate_signals(df, n_corta, n_larga, ratio_v, n_conf, hold_max):
    ind = indicators(df, n_corta, n_larga, ratio_v, n_conf, hold_max)

    contraccion_confirmada = ind["contraccion_confirmada"] > 0
    expansion = ind["vol_corta"] >= ind["vol_larga"]

    entries = contraccion_confirmada & ~contraccion_confirmada.shift(1).fillna(False)

    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_arr = entries.to_numpy()
    expansion_arr = expansion.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_pos += 1
            if expansion_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        if not in_position and entries_arr[i] and not exits_arr[i]:
            in_position = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits