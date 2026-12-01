import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
    "vol_floor": (0.5, 2.0, "float"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max, vol_floor):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = log_a - log_b

    mean_r = r.rolling(window=z_window, min_periods=z_window).mean()
    std_r = r.rolling(window=z_window, min_periods=z_window).std()

    z = (r - mean_r) / std_r

    median_std = std_r.rolling(window=250, min_periods=250).median()
    dislocated = std_r > (vol_floor * median_std)

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["mean_r"] = mean_r
    out["std_r"] = std_r
    out["z"] = z
    out["median_std"] = median_std
    out["dislocated"] = dislocated

    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max, vol_floor):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max, vol_floor)
    z = ind["z"]
    dislocated = ind["dislocated"].fillna(False)

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = z.notna()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.values
    dis_vals = dislocated.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]
        di = dis_vals[i]

        if position == 0:
            if di and zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif di and zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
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