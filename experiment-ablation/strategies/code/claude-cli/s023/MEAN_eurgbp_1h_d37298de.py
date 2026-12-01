import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (20, 80, "int"),
    "z_entry": (1.0, 2.5, "float"),
    "z_exit": (-0.5, 0.5, "float"),
    "max_bars": (10, 60, "int"),
}


def indicators(df, n, z_entry, z_exit, max_bars):
    close = df["close"]
    media = close.rolling(n).mean()
    std = close.rolling(n).std()
    z = (close - media) / std

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["std"] = std
    out["z"] = z
    return out


def generate_signals(df, n, z_entry, z_exit, max_bars):
    close = df["close"]
    open_ = df["open"]

    media = close.rolling(n).mean()
    std = close.rolling(n).std()
    z = (close - media) / std

    absorcion = close > open_
    raw_entry = (z < -z_entry) & absorcion

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    z_vals = z.to_numpy()
    entry_vals = raw_entry.to_numpy()
    n_rows = len(df)

    entries_arr = np.zeros(n_rows, dtype=bool)
    exits_arr = np.zeros(n_rows, dtype=bool)

    for i in range(n_rows):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if zi >= z_exit or bars_in_trade >= max_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits