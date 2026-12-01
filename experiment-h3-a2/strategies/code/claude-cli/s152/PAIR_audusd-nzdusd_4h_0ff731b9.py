import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "vol_n": (5, 60, "int"),
    "hold_max": (10, 200, "int"),
}


def _log_ratio_and_vols(df_a, df_b, z_win, vol_n):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    z_mean = log_ratio.rolling(z_win).mean()
    z_std = log_ratio.rolling(z_win).std()
    zscore = (log_ratio - z_mean) / z_std

    ret_a = np.log(close_a) - np.log(close_a.shift(1))
    ret_b = np.log(close_b) - np.log(close_b.shift(1))
    vol_a = ret_a.rolling(vol_n).std()
    vol_b = ret_b.rolling(vol_n).std()
    vol_ratio = vol_b / vol_a

    return idx, log_ratio, z_mean, z_std, zscore, vol_a, vol_b, vol_ratio


def indicators(df_a, df_b, z_win, z_entrada, z_salida, vol_n, hold_max):
    idx, log_ratio, z_mean, z_std, zscore, vol_a, vol_b, vol_ratio = _log_ratio_and_vols(
        df_a, df_b, z_win, vol_n
    )
    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["z_mean"] = z_mean
    out["z_std"] = z_std
    out["zscore"] = zscore
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, z_win, z_entrada, z_salida, vol_n, hold_max):
    idx, log_ratio, z_mean, z_std, zscore, vol_a, vol_b, vol_ratio = _log_ratio_and_vols(
        df_a, df_b, z_win, vol_n
    )

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    n = len(idx)
    z_vals = zscore.values
    vol_a_vals = vol_a.values
    vol_b_vals = vol_b.values

    position = 0
    entry_i = -1

    for i in range(n):
        z_i = z_vals[i]
        va_i = vol_a_vals[i]
        vb_i = vol_b_vals[i]

        if np.isnan(z_i) or np.isnan(va_i) or np.isnan(vb_i):
            continue

        vol_cond = vb_i > va_i

        if position == 0:
            if z_i < -z_entrada and vol_cond:
                entries_long.iloc[i] = True
                position = 1
                entry_i = i
            elif z_i > z_entrada and vol_cond:
                entries_short.iloc[i] = True
                position = -1
                entry_i = i
        elif position == 1:
            bars_held = i - entry_i
            if abs(z_i) < z_salida or bars_held >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                entry_i = -1
        elif position == -1:
            bars_held = i - entry_i
            if abs(z_i) < z_salida or bars_held >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                entry_i = -1

    return entries_long, exits_long, entries_short, exits_short