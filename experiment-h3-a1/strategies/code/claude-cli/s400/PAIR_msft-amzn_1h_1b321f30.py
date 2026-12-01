import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (5, 30, "int"),
}


def _zscore(df_a, df_b, z_window):
    log_spread = np.log(df_a["close"] / df_b["close"])
    mean = log_spread.rolling(window=z_window, min_periods=z_window).mean()
    std = log_spread.rolling(window=z_window, min_periods=z_window).std()
    z = (log_spread - mean) / std
    return log_spread, mean, std, z


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    log_spread, mean, std, z = _zscore(df_a, df_b, z_window)
    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    _, _, _, z = _zscore(df_a, df_b, z_window)

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entry:
                position = 1
                bars_in_pos = 0
                entries_long.iloc[i] = True
            elif zi > z_entry:
                position = -1
                bars_in_pos = 0
                entries_short.iloc[i] = True
        elif position == 1:
            bars_in_pos += 1
            if zi > -z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi < z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short