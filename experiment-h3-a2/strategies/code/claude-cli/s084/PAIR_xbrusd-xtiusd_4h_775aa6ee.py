import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (60, 260, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "max_hold": (20, 300, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, z_stop, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = close_a - close_b

    mean = spread.rolling(window=z_win, min_periods=z_win).mean()
    std = spread.rolling(window=z_win, min_periods=z_win).std()

    zscore = (spread - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, z_stop, max_hold):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, z_stop, max_hold)
    z = ind["zscore"]
    z_prev = z.shift(1)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    z_prev_vals = z_prev.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zpi = z_prev_vals[i]

        if np.isnan(zi) or np.isnan(zpi):
            continue

        if position == 0:
            # Entrada en largo del spread: cruce hacia abajo por debajo de -z_entry
            if zpi >= -z_entry and zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            # Entrada en corto del spread: cruce hacia arriba por encima de +z_entry
            elif zpi <= z_entry and zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_exit or zi <= -z_stop or bars_in_pos >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if zi <= z_exit or zi >= z_stop or bars_in_pos >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short