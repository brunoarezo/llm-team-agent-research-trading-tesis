import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "consenso_min": (2, 5, "int"),
    "consenso_salida": (1, 4, "int"),
    "slope_len": (6, 72, "int"),
    "max_hold": (20, 300, "int"),
}

_HORIZONS = (6, 12, 24, 48, 96)


def indicators(df, consenso_min, consenso_salida, slope_len, max_hold):
    close = df["close"]

    # Signo del retorno (bool positivo) para cada horizonte fijo
    sign_cols = {}
    for h in _HORIZONS:
        ret_h = close / close.shift(h) - 1.0
        sign_cols[f"sign_{h}"] = (ret_h > 0).astype(float)

    sign_df = pd.DataFrame(sign_cols, index=df.index)
    consenso = sign_df.sum(axis=1)

    # Pendiente simple: diferencia normalizada sobre slope_len barras
    slope = (close - close.shift(slope_len)) / slope_len

    out = pd.DataFrame(index=df.index)
    out["consenso"] = consenso
    out["slope"] = slope
    for h in _HORIZONS:
        out[f"sign_{h}"] = sign_cols[f"sign_{h}"]

    return out


def generate_signals(df, consenso_min, consenso_salida, slope_len, max_hold):
    ind = indicators(df, consenso_min, consenso_salida, slope_len, max_hold)
    consenso = ind["consenso"]
    slope = ind["slope"]

    valid = consenso.notna() & slope.notna()

    long_condition = valid & (consenso >= consenso_min) & (slope > 0)
    exit_condition = valid & (consenso < consenso_salida)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    long_arr = long_condition.values
    exit_arr = exit_condition.values
    valid_arr = valid.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_arr[i]:
            if in_position:
                bars_in_position += 1
                if bars_in_position >= max_hold:
                    exits_arr[i] = True
                    in_position = False
                    bars_in_position = 0
            continue

        if not in_position:
            if long_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_arr[i] or bars_in_position >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits