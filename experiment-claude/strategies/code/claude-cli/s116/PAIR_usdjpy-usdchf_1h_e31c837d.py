import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (10, 80, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    mean_a = log_a.rolling(z_window).mean()
    std_a = log_a.rolling(z_window).std()
    mean_b = log_b.rolling(z_window).mean()
    std_b = log_b.rolling(z_window).std()

    z_a = (log_a - mean_a) / std_a
    z_b = (log_b - mean_b) / std_b

    spread = z_a - z_b

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread"] = spread
    out["spread_prev"] = spread.shift(1)
    out["abs_spread"] = spread.abs()
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max)
    spread = ind["spread"]
    spread_prev = ind["spread_prev"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = spread.notna() & spread_prev.notna()

    # Primer cruce hacia abajo de -z_entry -> entrada largo del spread
    cross_down = valid & (spread < -z_entry) & (spread_prev >= -z_entry)
    # Primer cruce hacia arriba de +z_entry -> entrada corto del spread
    cross_up = valid & (spread > z_entry) & (spread_prev <= z_entry)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    spread_vals = spread.to_numpy()
    cross_down_vals = cross_down.to_numpy()
    cross_up_vals = cross_up.to_numpy()
    valid_vals = valid.to_numpy()

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        s = spread_vals[i]
        is_valid = valid_vals[i]

        if position == 1:
            bars_in_pos += 1
            if is_valid and (abs(s) <= z_exit or bars_in_pos >= hold_max):
                exits_long_arr[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if is_valid and (abs(s) <= z_exit or bars_in_pos >= hold_max):
                exits_short_arr[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if cross_down_vals[i]:
                entries_long_arr[i] = True
                position = 1
                bars_in_pos = 0
            elif cross_up_vals[i]:
                entries_short_arr[i] = True
                position = -1
                bars_in_pos = 0

    entries_long = pd.Series(entries_long_arr, index=idx)
    exits_long = pd.Series(exits_long_arr, index=idx)
    entries_short = pd.Series(entries_short_arr, index=idx)
    exits_short = pd.Series(exits_short_arr, index=idx)

    return entries_long, exits_long, entries_short, exits_short