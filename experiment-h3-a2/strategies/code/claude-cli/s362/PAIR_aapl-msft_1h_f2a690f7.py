import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 0.8, "float"),
    "hold_max": (10, 150, "int"),
    "vol_floor": (0.1, 0.9, "float"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max, vol_floor):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mu = log_ratio.rolling(window=z_window, min_periods=z_window).mean()
    sigma = log_ratio.rolling(window=z_window, min_periods=z_window).std()

    z = (log_ratio - mu) / sigma

    sigma_avg = sigma.rolling(window=z_window, min_periods=z_window).mean()
    vol_ok = sigma > (vol_floor * sigma_avg)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["mu"] = mu
    out["sigma"] = sigma
    out["z"] = z
    out["sigma_avg"] = sigma_avg
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max, vol_floor):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max, vol_floor)
    z = ind["z"]
    vol_ok = ind["vol_ok"]

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ok = vol_ok_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if ok and zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif ok and zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short