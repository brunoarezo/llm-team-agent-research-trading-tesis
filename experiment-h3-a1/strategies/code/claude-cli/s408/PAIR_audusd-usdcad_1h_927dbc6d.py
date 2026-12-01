import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "zwin": (30, 600, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.2, "float"),
    "hold_max": (10, 150, "int"),
    "z_stop": (3.0, 7.0, "float"),
}


def _zscore(df_a, df_b, zwin):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a + log_b
    mean = s.rolling(zwin).mean().shift(1)
    std = s.rolling(zwin).std().shift(1)
    z = (s - mean) / std
    return s, mean, std, z


def indicators(df_a, df_b, zwin, z_entry, z_exit, hold_max, z_stop):
    s, mean, std, z = _zscore(df_a, df_b, zwin)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, zwin, z_entry, z_exit, hold_max, z_stop):
    _, _, _, z = _zscore(df_a, df_b, zwin)

    n = len(z)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    z_vals = z.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            do_exit = False

            if abs(zi) < z_exit:
                do_exit = True
            elif bars_in_pos >= hold_max:
                do_exit = True
            elif abs(zi) > z_stop:
                do_exit = True

            if do_exit:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=z.index)
    exits_long = pd.Series(exits_long, index=z.index)
    entries_short = pd.Series(entries_short, index=z.index)
    exits_short = pd.Series(exits_short, index=z.index)

    return entries_long, exits_long, entries_short, exits_short