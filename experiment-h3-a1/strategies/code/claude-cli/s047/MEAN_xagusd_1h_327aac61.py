import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "k_sd": (1.0, 3.5, "float"),
    "h_ini": (12, 18, "int"),
    "hold_max": (3, 24, "int"),
}


def indicators(df, n_ma, k_sd, h_ini, hold_max):
    close = df["close"]

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()
    ret = close.pct_change()
    sd = ret.rolling(window=n_ma, min_periods=n_ma).std()

    dist = close - ma
    dist_sd = sd * ma
    z = dist / dist_sd.replace(0, np.nan)

    hour = pd.Series(df.index.hour, index=df.index)
    h_end = (h_ini + 2) % 24
    if h_ini <= h_end:
        in_window = (hour >= h_ini) & (hour < h_end)
    else:
        in_window = (hour >= h_ini) | (hour < h_end)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ret_std"] = sd
    out["dist_z"] = z
    out["in_window"] = in_window.astype(float)

    return out


def generate_signals(df, n_ma, k_sd, h_ini, hold_max):
    close = df["close"]
    ind = indicators(df, n_ma, k_sd, h_ini, hold_max)

    ma = ind["ma"]
    z = ind["dist_z"]
    in_window = ind["in_window"].astype(bool)

    raw_entry = (z < -k_sd) & in_window & ma.notna() & z.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    close_vals = close.values
    ma_vals = ma.values
    entry_vals = raw_entry.values

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            revert = (not np.isnan(ma_vals[i])) and (close_vals[i] > ma_vals[i])
            timed_out = bars_held >= hold_max
            if revert or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits