import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 160, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.2, 1.4, "float"),
    "hold_max": (10, 60, "int"),
    "min_sd": (0.0005, 0.01, "float"),
}


def _log_ratio_stats(df_a, df_b, lookback):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a / close_b)
    mean_r = log_ratio.rolling(window=lookback, min_periods=lookback).mean()
    std_r = log_ratio.rolling(window=lookback, min_periods=lookback).std()

    std_safe = std_r.replace(0.0, np.nan)
    z = (log_ratio - mean_r) / std_safe

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "mean_r": mean_r,
            "std_r": std_r,
            "z": z,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, min_sd):
    return _log_ratio_stats(df_a, df_b, lookback)


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max, min_sd):
    ind = _log_ratio_stats(df_a, df_b, lookback)
    idx = ind.index
    n = len(idx)

    z_vals = ind["z"].to_numpy()
    sd_vals = ind["std_r"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    stop_z = entry_z + 1.5
    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(n):
        zi = z_vals[i]
        sdi = sd_vals[i]

        if np.isnan(zi) or np.isnan(sdi):
            continue

        if position == 0:
            if sdi > min_sd and zi < -entry_z:
                entradas_largo[i] = True
                position = 1
                entry_bar = i
            elif sdi > min_sd and zi > entry_z:
                entradas_corto[i] = True
                position = -1
                entry_bar = i

        elif position == 1:
            bars_held = i - entry_bar
            if (abs(zi) < exit_z) or (bars_held >= hold_max) or (abs(zi) > stop_z):
                salidas_largo[i] = True
                position = 0
                entry_bar = -1

        elif position == -1:
            bars_held = i - entry_bar
            if (abs(zi) < exit_z) or (bars_held >= hold_max) or (abs(zi) > stop_z):
                salidas_corto[i] = True
                position = 0
                entry_bar = -1

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto