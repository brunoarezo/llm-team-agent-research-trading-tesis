import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
    "k_max": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, n_z, z_in, z_out, hold_max, k_max):
    n_z_i = int(round(n_z))
    hold_max_i = int(round(hold_max))

    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    mean_spread = spread.rolling(window=n_z_i, min_periods=n_z_i).mean()
    std_spread = spread.rolling(window=n_z_i, min_periods=n_z_i).std()

    z = (spread - mean_spread) / std_spread

    vol_window = n_z_i * 4
    median_std = std_spread.rolling(window=vol_window, min_periods=vol_window).median()
    vol_ratio = std_spread / median_std

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean_spread"] = mean_spread
    out["std_spread"] = std_spread
    out["z"] = z
    out["median_std"] = median_std
    out["vol_ratio"] = vol_ratio
    out["regime_ok"] = vol_ratio <= k_max

    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, hold_max, k_max):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, hold_max, k_max)
    hold_max_i = int(round(hold_max))

    z = ind["z"]
    regime_ok = ind["regime_ok"].fillna(False)

    valid = z.notna() & regime_ok

    raw_long_entry = valid & (z < -z_in)
    raw_short_entry = valid & (z > z_in)
    exit_cond = z.abs() < z_out

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    raw_long_arr = raw_long_entry.to_numpy()
    raw_short_arr = raw_short_entry.to_numpy()
    exit_arr = exit_cond.fillna(False).to_numpy()
    z_valid_arr = z.notna().to_numpy()

    long_entry_arr = np.zeros(n, dtype=bool)
    long_exit_arr = np.zeros(n, dtype=bool)
    short_entry_arr = np.zeros(n, dtype=bool)
    short_exit_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if raw_long_arr[i]:
                position = 1
                bars_in_pos = 0
                long_entry_arr[i] = True
            elif raw_short_arr[i]:
                position = -1
                bars_in_pos = 0
                short_entry_arr[i] = True
        elif position == 1:
            bars_in_pos += 1
            should_exit = False
            if z_valid_arr[i] and exit_arr[i]:
                should_exit = True
            elif bars_in_pos >= hold_max_i:
                should_exit = True
            if should_exit:
                long_exit_arr[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            should_exit = False
            if z_valid_arr[i] and exit_arr[i]:
                should_exit = True
            elif bars_in_pos >= hold_max_i:
                should_exit = True
            if should_exit:
                short_exit_arr[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(long_entry_arr, index=df_a.index)
    salidas_largo = pd.Series(long_exit_arr, index=df_a.index)
    entradas_corto = pd.Series(short_entry_arr, index=df_a.index)
    salidas_corto = pd.Series(short_exit_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto