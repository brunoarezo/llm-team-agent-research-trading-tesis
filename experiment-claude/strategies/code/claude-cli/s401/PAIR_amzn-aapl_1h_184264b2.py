import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (30, 300, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "hold_max": (10, 90, "int"),
}


def _zscore(df_a, df_b, z_window):
    spread = np.log(df_a["close"]) - np.log(df_b["close"])
    mean = spread.rolling(window=z_window, min_periods=z_window).mean()
    std = spread.rolling(window=z_window, min_periods=z_window).std()
    z = (spread - mean) / std.replace(0.0, np.nan)
    return spread, mean, std, z


def indicators(df_a, df_b, z_window, entry_z, exit_z, hold_max):
    spread, mean, std, z = _zscore(df_a, df_b, z_window)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, z_window, entry_z, exit_z, hold_max):
    _, _, _, z = _zscore(df_a, df_b, z_window)
    n = len(z)

    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_held = 0
    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position != 0:
                bars_held += 1
            continue

        if position == 0:
            if zi < -entry_z:
                position = 1
                bars_held = 0
                entries_long.iloc[i] = True
            elif zi > entry_z:
                position = -1
                bars_held = 0
                entries_short.iloc[i] = True
        elif position == 1:
            bars_held += 1
            if abs(zi) <= exit_z or bars_held >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if abs(zi) <= exit_z or bars_held >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short