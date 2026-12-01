import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "band_mult": (1.5, 4.0, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, band_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    mean = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    std = log_ratio.rolling(window=z_win, min_periods=z_win).std()

    z = (log_ratio - mean) / std

    dist_bands = (log_ratio - mean).abs() / std

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["dist_bands"] = dist_bands
    return out


def generate_signals(df_a, df_b, z_win, z_entry, band_mult, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entry, band_mult, hold_max)
    z = ind["z"]
    dist_bands = ind["dist_bands"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_prev = z.shift(1)
    dist_prev = dist_bands.shift(1)

    z_vals = z.to_numpy()
    z_prev_vals = z_prev.to_numpy()
    dist_prev_vals = dist_prev.to_numpy()

    cond_regime = dist_prev_vals <= band_mult

    raw_long_entry = (z_vals < -z_entry) & cond_regime
    raw_short_entry = (z_vals > z_entry) & cond_regime

    # cruce de cero para salida por reversión completa
    cross_zero_up = (z_prev_vals < 0) & (z_vals >= 0)
    cross_zero_down = (z_prev_vals > 0) & (z_vals <= 0)

    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    bars_in_pos = 0

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if np.isnan(z_vals[i]) or np.isnan(z_prev_vals[i]) or np.isnan(dist_prev_vals[i]):
            continue

        if position == 1:
            bars_in_pos += 1
            if cross_zero_up[i] or bars_in_pos >= hold_max:
                exits_long_arr[i] = True
                position = 0
                bars_in_pos = 0
                continue

        elif position == -1:
            bars_in_pos += 1
            if cross_zero_down[i] or bars_in_pos >= hold_max:
                exits_short_arr[i] = True
                position = 0
                bars_in_pos = 0
                continue

        if position == 0:
            if raw_long_entry[i]:
                entries_long_arr[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_entry[i]:
                entries_short_arr[i] = True
                position = -1
                bars_in_pos = 0

    entries_long = pd.Series(entries_long_arr, index=idx)
    exits_long = pd.Series(exits_long_arr, index=idx)
    entries_short = pd.Series(entries_short_arr, index=idx)
    exits_short = pd.Series(exits_short_arr, index=idx)

    return entries_long, exits_long, entries_short, exits_short