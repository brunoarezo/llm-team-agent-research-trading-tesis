import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "max_hold": (2, 24, "int"),
}


def indicators(df_a, df_b, lookback, z_window, z_entry, z_exit, max_hold):
    log_close_a = np.log(df_a["close"])
    log_close_b = np.log(df_b["close"])

    ret_a = log_close_a - log_close_a.shift(lookback)
    ret_b = log_close_b - log_close_b.shift(lookback)

    d = ret_a - ret_b
    d_std = d.rolling(z_window).std()

    z = d / d_std

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["d_std"] = d_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lookback, z_window, z_entry, z_exit, max_hold):
    ind = indicators(df_a, df_b, lookback, z_window, z_entry, z_exit, max_hold)
    z = ind["z"]

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    valid = ~np.isnan(z_vals)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]

        if position == 0:
            if zi <= -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zi) <= z_exit or bars_in_pos >= max_hold:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(zi) <= z_exit or bars_in_pos >= max_hold:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short