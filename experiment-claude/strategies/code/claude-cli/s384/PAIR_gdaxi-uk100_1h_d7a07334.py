import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _compute_core(df_a, df_b, ma_window):
    close_a = df_a["close"]
    close_b = df_b["close"]
    ratio = np.log(close_a) - np.log(close_b)

    mean = ratio.rolling(ma_window, min_periods=ma_window).mean()
    std = ratio.rolling(ma_window, min_periods=ma_window).std()

    long_window = 4 * ma_window
    std_long = ratio.rolling(long_window, min_periods=long_window).std()

    z = (ratio - mean) / std

    # Shift one bar: decisions use only information available at the close
    # of the previous bar.
    ratio_prev = ratio.shift(1)
    mean_prev = mean.shift(1)
    std_prev = std.shift(1)
    std_long_prev = std_long.shift(1)
    z_prev = z.shift(1)

    return ratio, mean, std, std_long, z, ratio_prev, mean_prev, std_prev, std_long_prev, z_prev


def indicators(df_a, df_b, ma_window, z_entry, z_exit, vol_mult, hold_max):
    (ratio, mean, std, std_long, z,
     ratio_prev, mean_prev, std_prev, std_long_prev, z_prev) = _compute_core(df_a, df_b, ma_window)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["mean"] = mean
    out["std"] = std
    out["std_long"] = std_long
    out["z"] = z
    out["ratio_prev"] = ratio_prev
    out["mean_prev"] = mean_prev
    out["std_prev"] = std_prev
    out["std_long_prev"] = std_long_prev
    out["z_prev"] = z_prev
    out["vol_ok"] = std_prev < (vol_mult * std_long_prev)
    return out


def generate_signals(df_a, df_b, ma_window, z_entry, z_exit, vol_mult, hold_max):
    (ratio, mean, std, std_long, z,
     ratio_prev, mean_prev, std_prev, std_long_prev, z_prev) = _compute_core(df_a, df_b, ma_window)

    valid = z_prev.notna() & std_prev.notna() & std_long_prev.notna()
    vol_ok = valid & (std_prev < (vol_mult * std_long_prev))

    cheap = valid & vol_ok & (z_prev < -z_entry)
    expensive = valid & vol_ok & (z_prev > z_entry)

    exit_reversion = valid & (z_prev.abs() < z_exit)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    cheap_arr = cheap.to_numpy()
    expensive_arr = expensive.to_numpy()
    exit_arr = exit_reversion.to_numpy()

    en_largo_v = np.zeros(n, dtype=bool)
    en_corto_v = np.zeros(n, dtype=bool)
    ent_largo_v = np.zeros(n, dtype=bool)
    sal_largo_v = np.zeros(n, dtype=bool)
    ent_corto_v = np.zeros(n, dtype=bool)
    sal_corto_v = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        if position == 1:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                sal_largo_v[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                sal_corto_v[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if cheap_arr[i]:
                ent_largo_v[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_arr[i]:
                ent_corto_v[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(ent_largo_v, index=df_a.index)
    salidas_largo = pd.Series(sal_largo_v, index=df_a.index)
    entradas_corto = pd.Series(ent_corto_v, index=df_a.index)
    salidas_corto = pd.Series(sal_corto_v, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto