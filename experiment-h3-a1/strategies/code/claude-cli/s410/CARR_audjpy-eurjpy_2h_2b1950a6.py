import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (30, 300, "int"),
    "entry_z": (0.5, 3.5, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "hold_max": (10, 150, "int"),
}


def _compute_z(df_a, df_b, z_window):
    close_a = df_a["close"]
    close_b = df_b["close"]

    common_index = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[common_index]
    close_b = close_b.loc[common_index]

    spread = np.log(close_a) - np.log(close_b)

    mean = spread.rolling(window=z_window, min_periods=z_window).mean()
    std = spread.rolling(window=z_window, min_periods=z_window).std()

    z = (spread - mean) / std.replace(0.0, np.nan)

    return spread, mean, std, z


def indicators(df_a, df_b, z_window, entry_z, exit_z, hold_max):
    spread, mean, std, z = _compute_z(df_a, df_b, z_window)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z

    return out


def generate_signals(df_a, df_b, z_window, entry_z, exit_z, hold_max):
    spread, mean, std, z = _compute_z(df_a, df_b, z_window)

    idx = z.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            if position == 1:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0
            continue

        if position == 0:
            if zv < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zv > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zv > -exit_z or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zv < exit_z or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short