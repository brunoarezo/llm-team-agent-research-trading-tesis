import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_win": (20, 200, "int"),
    "z_ent": (1.0, 3.0, "float"),
    "z_sal": (0.1, 1.0, "float"),
    "vol_min": (0.3, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def _spread_z(df_a, df_b, n_win):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    cum_a = ret_a.rolling(window=n_win, min_periods=n_win).sum()
    cum_b = ret_b.rolling(window=n_win, min_periods=n_win).sum()

    diff = cum_a - cum_b
    diff_std = diff.rolling(window=n_win, min_periods=n_win).std()
    diff_mean = diff.rolling(window=n_win, min_periods=n_win).mean()

    z = (diff - diff_mean) / diff_std.replace(0, np.nan)

    return diff, diff_mean, diff_std, z


def indicators(df_a, df_b, n_win, z_ent, z_sal, vol_min, hold_max):
    diff, diff_mean, diff_std, z = _spread_z(df_a, df_b, n_win)

    vol_median = diff_std.expanding(min_periods=n_win).median()
    vol_ratio = diff_std / vol_median.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["diff"] = diff
    out["diff_mean"] = diff_mean
    out["diff_std"] = diff_std
    out["z"] = z
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio

    return out


def generate_signals(df_a, df_b, n_win, z_ent, z_sal, vol_min, hold_max):
    ind = indicators(df_a, df_b, n_win, z_ent, z_sal, vol_min, hold_max)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    valid = z.notna() & vol_ratio.notna()
    vol_ok = vol_ratio >= vol_min

    raw_long_entry = (z < -z_ent) & vol_ok & valid
    raw_short_entry = (z > z_ent) & vol_ok & valid
    exit_signal = (z.abs() < z_sal) & valid

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    raw_long_entry_vals = raw_long_entry.values
    raw_short_entry_vals = raw_short_entry.values
    exit_vals = exit_signal.values

    long_entry_out = np.zeros(n, dtype=bool)
    long_exit_out = np.zeros(n, dtype=bool)
    short_entry_out = np.zeros(n, dtype=bool)
    short_exit_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if raw_long_entry_vals[i]:
                long_entry_out[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_entry_vals[i]:
                short_entry_out[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                long_exit_out[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                short_exit_out[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(long_entry_out, index=df_a.index)
    salidas_largo = pd.Series(long_exit_out, index=df_a.index)
    entradas_corto = pd.Series(short_entry_out, index=df_a.index)
    salidas_corto = pd.Series(short_exit_out, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto