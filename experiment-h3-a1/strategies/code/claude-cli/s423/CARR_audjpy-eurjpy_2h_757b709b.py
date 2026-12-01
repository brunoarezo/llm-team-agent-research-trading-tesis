import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (60, 480, "int"),
    "z_entry": (1.25, 2.5, "float"),
    "z_exit": (0.0, 0.5, "float"),
    "hold_max": (24, 96, "int"),
}


def _spread_z(df_a, df_b, lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    mean = spread.rolling(lookback, min_periods=lookback).mean()
    std = spread.rolling(lookback, min_periods=lookback).std(ddof=0)
    z = (spread - mean) / std.replace(0.0, np.nan)
    return spread, mean, std, z


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    spread, mean, std, z = _spread_z(df_a, df_b, lookback)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    _, _, _, z = _spread_z(df_a, df_b, lookback)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values
    in_position = False
    bars_in_position = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            if in_position:
                bars_in_position += 1
            continue

        if in_position:
            bars_in_position += 1
            if zi > -z_exit or bars_in_position >= hold_max:
                salidas_largo.iloc[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                in_position = True
                bars_in_position = 0

    # Estrategia solo direccional: nunca se opera el lado corto del spread.
    return entradas_largo, salidas_largo, entradas_corto, salidas_corto