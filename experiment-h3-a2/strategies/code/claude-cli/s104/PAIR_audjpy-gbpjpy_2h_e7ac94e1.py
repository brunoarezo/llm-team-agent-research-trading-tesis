import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lb": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "max_hold": (10, 150, "int"),
}


def indicators(df_a, df_b, lb, z_entry, z_exit, z_stop, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    mean = spread.rolling(window=lb, min_periods=lb).mean()
    std = spread.rolling(window=lb, min_periods=lb).std()
    z = (spread - mean) / std

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lb, z_entry, z_exit, z_stop, max_hold):
    ind = indicators(df_a, df_b, lb, z_entry, z_exit, z_stop, max_hold)
    z = ind["z"]
    n = len(z)

    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_exit or abs(zi) > z_stop or bars_in_pos >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_exit or abs(zi) > z_stop or bars_in_pos >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short