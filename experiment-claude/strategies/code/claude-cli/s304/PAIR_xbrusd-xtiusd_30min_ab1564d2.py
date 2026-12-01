import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (2, 20, "int"),
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ret_n, z_window, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ret_a = np.log(close_a / close_a.shift(ret_n))
    log_ret_b = np.log(close_b / close_b.shift(ret_n))

    spread = log_ret_a - log_ret_b

    mean_spread = spread.rolling(z_window).mean()
    std_spread = spread.rolling(z_window).std()

    z = (spread - mean_spread) / std_spread.replace(0, np.nan)

    out = pd.DataFrame(index=spread.index)
    out["log_ret_a"] = log_ret_a
    out["log_ret_b"] = log_ret_b
    out["spread"] = spread
    out["mean_spread"] = mean_spread
    out["std_spread"] = std_spread
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ret_n, z_window, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, ret_n, z_window, z_entry, z_exit, hold_max)
    z = ind["z"]

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    z_vals = z.values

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
        else:
            bars_in_pos += 1
            close_by_zero = abs(zi) < z_exit
            close_by_time = bars_in_pos >= hold_max

            if position == 1 and (close_by_zero or close_by_time):
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (close_by_zero or close_by_time):
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short