import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "vol_window": (100, 400, "int"),
    "hold_max": (10, 120, "int"),
}


def _common_index(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    return idx.sort_values()


def indicators(df_a, df_b, ventana, z_entry, z_exit, vol_window, hold_max):
    idx = _common_index(df_a, df_b)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a / close_b)

    roll_mean = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    roll_std = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    zscore = (log_ratio - roll_mean) / roll_std

    ret = log_ratio.diff()
    ret_dispersion = ret.rolling(window=ventana, min_periods=ventana).std()

    dispersion_median_ref = ret_dispersion.rolling(
        window=vol_window, min_periods=max(10, vol_window // 4)
    ).median()

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "roll_mean": roll_mean,
            "roll_std": roll_std,
            "zscore": zscore,
            "ret_dispersion": ret_dispersion,
            "dispersion_median_ref": dispersion_median_ref,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, vol_window, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, vol_window, hold_max)
    idx = ind.index
    n = len(idx)

    zscore = ind["zscore"].values
    disp = ind["ret_dispersion"].values
    disp_ref = ind["dispersion_median_ref"].values

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_held = 0

    for i in range(n):
        z = zscore[i]
        d = disp[i]
        dref = disp_ref[i]

        if np.isnan(z) or np.isnan(d) or np.isnan(dref):
            continue

        if state == 0:
            wide_enough = d > dref
            if wide_enough and z < -z_entry:
                entries_long[i] = True
                state = 1
                bars_held = 0
            elif wide_enough and z > z_entry:
                entries_short[i] = True
                state = -1
                bars_held = 0

        elif state == 1:
            bars_held += 1
            if abs(z) <= z_exit or bars_held >= hold_max:
                exits_long[i] = True
                state = 0
                bars_held = 0

        elif state == -1:
            bars_held += 1
            if abs(z) <= z_exit or bars_held >= hold_max:
                exits_short[i] = True
                state = 0
                bars_held = 0

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto