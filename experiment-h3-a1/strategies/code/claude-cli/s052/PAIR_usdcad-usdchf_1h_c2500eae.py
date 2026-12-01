import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_win": (10, 60, "int"),
    "acum_win": (5, 60, "int"),
    "z_win": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "hold_max": (10, 150, "int"),
}


def _spread_frame(df_a, df_b, vol_win, acum_win, z_win):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    vol_a = ret_a.rolling(vol_win).std()
    vol_b = ret_b.rolling(vol_win).std()

    norm_ret_a = ret_a / vol_a
    norm_ret_b = ret_b / vol_b

    cum_norm_a = norm_ret_a.rolling(acum_win).sum()
    cum_norm_b = norm_ret_b.rolling(acum_win).sum()

    spread = cum_norm_a - cum_norm_b
    spread_mean = spread.rolling(z_win).mean()
    spread_std = spread.rolling(z_win).std()
    zscore = (spread - spread_mean) / spread_std

    out = pd.DataFrame({
        "log_a": log_a,
        "log_b": log_b,
        "ret_a": ret_a,
        "ret_b": ret_b,
        "vol_a": vol_a,
        "vol_b": vol_b,
        "norm_ret_a": norm_ret_a,
        "norm_ret_b": norm_ret_b,
        "cum_norm_a": cum_norm_a,
        "cum_norm_b": cum_norm_b,
        "spread": spread,
        "spread_mean": spread_mean,
        "spread_std": spread_std,
        "zscore": zscore,
    }, index=idx)
    return out


def indicators(df_a, df_b, vol_win, acum_win, z_win, z_entry, hold_max):
    return _spread_frame(df_a, df_b, vol_win, acum_win, z_win)


def generate_signals(df_a, df_b, vol_win, acum_win, z_win, z_entry, hold_max):
    ind = _spread_frame(df_a, df_b, vol_win, acum_win, z_win)
    idx = ind.index
    z = ind["zscore"].values
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0
    bars_held = 0
    prev_z = np.nan

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            prev_z = zi
            continue

        if position == 0:
            if zi < -z_entry:
                entradas_largo[i] = True
                position = 1
                bars_held = 0
            elif zi > z_entry:
                entradas_corto[i] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            crossed_zero = (not np.isnan(prev_z)) and (prev_z < 0) and (zi >= 0)
            if crossed_zero or bars_held >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            crossed_zero = (not np.isnan(prev_z)) and (prev_z > 0) and (zi <= 0)
            if crossed_zero or bars_held >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_held = 0

        prev_z = zi

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto