import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_n": (10, 80, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, z_n, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Retornos logarítmicos acumulados sobre `lookback` barras (sin usar futuro)
    ret_a = log_a - log_a.shift(lookback)
    ret_b = log_b - log_b.shift(lookback)

    # Normalización por la desviación típica del mismo tramo (rolling, no expandiendo hacia el futuro)
    std_a = ret_a.rolling(lookback, min_periods=lookback).std()
    std_b = ret_b.rolling(lookback, min_periods=lookback).std()

    norm_a = ret_a / std_a.replace(0.0, np.nan)
    norm_b = ret_b / std_b.replace(0.0, np.nan)

    spread = norm_a - norm_b

    spread_mean = spread.rolling(z_n, min_periods=z_n).mean()
    spread_std = spread.rolling(z_n, min_periods=z_n).std()

    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, lookback, z_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_n, z_entry, z_exit, hold_max)
    z = ind["zscore"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            # sin dato válido: no se puede evaluar señal, mantener estado sin señal
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zv < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zv > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zv > -z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zv < z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short