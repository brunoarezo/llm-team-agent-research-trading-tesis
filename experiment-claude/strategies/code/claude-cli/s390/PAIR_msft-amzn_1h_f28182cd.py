import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (5, 150, "int"),
}


def indicators(df_a, df_b, z_win, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    mean = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    std = log_ratio.rolling(window=z_win, min_periods=z_win).std()

    zscore = (log_ratio - mean) / std.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["zscore_prev"] = zscore.shift(1)

    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, hold_max)
    zscore = ind["zscore"]
    zscore_prev = ind["zscore_prev"]

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = zscore.notna() & zscore_prev.notna()

    # Entrada en largo del spread: MSFT barato frente a AMZN.
    # Confirmación de dos barras: z actual y previo por debajo de -z_in.
    raw_entry_long = valid & (zscore < -z_in) & (zscore_prev < -z_in)

    # Entrada en corto del spread: MSFT caro frente a AMZN (simétrico).
    raw_entry_short = valid & (zscore > z_in) & (zscore_prev > z_in)

    # Salida por reversión a la media (umbral de salida más estrecho que el de entrada).
    raw_exit_long = valid & (zscore >= -z_out)
    raw_exit_short = valid & (zscore <= z_out)

    in_position = 0  # 0 = sin posición, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = zscore.values
    z_prev_vals = zscore_prev.values
    valid_vals = valid.values

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            continue

        z = z_vals[i]
        z_prev = z_prev_vals[i]

        if in_position == 0:
            if z < -z_in and z_prev < -z_in:
                entries_long_arr[i] = True
                in_position = 1
                bars_in_pos = 0
            elif z > z_in and z_prev > z_in:
                entries_short_arr[i] = True
                in_position = -1
                bars_in_pos = 0
        elif in_position == 1:
            bars_in_pos += 1
            if z >= -z_out or bars_in_pos >= hold_max:
                exits_long_arr[i] = True
                in_position = 0
                bars_in_pos = 0
        elif in_position == -1:
            bars_in_pos += 1
            if z <= z_out or bars_in_pos >= hold_max:
                exits_short_arr[i] = True
                in_position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long_arr, index=idx)
    exits_long = pd.Series(exits_long_arr, index=idx)
    entries_short = pd.Series(entries_short_arr, index=idx)
    exits_short = pd.Series(exits_short_arr, index=idx)

    return entries_long, exits_long, entries_short, exits_short