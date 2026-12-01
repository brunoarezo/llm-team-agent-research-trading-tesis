import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_media": (14, 84, "int"),
    "n_acum": (5, 30, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_media, n_acum, z_entrada, z_salida, hold_max):
    close = df["close"]

    sma = close.rolling(window=n_media, min_periods=n_media).mean()
    ret = close.pct_change()
    std_ret = ret.rolling(window=n_media, min_periods=n_media).std()

    z = (close - sma) / (std_ret * close)

    ret_acum = close.pct_change(periods=n_acum)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std_ret"] = std_ret
    out["z"] = z
    out["ret_acum"] = ret_acum
    return out


def generate_signals(df, n_media, n_acum, z_entrada, z_salida, hold_max):
    ind = indicators(df, n_media, n_acum, z_entrada, z_salida, hold_max)
    z = ind["z"]
    ret_acum = ind["ret_acum"]

    valid = z.notna() & ret_acum.notna()

    raw_entry = (z < -z_entrada) & (ret_acum < 0) & valid
    raw_exit_signal = (z >= -z_salida) & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_vals = raw_entry.to_numpy()
    exit_vals = raw_exit_signal.to_numpy()
    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_vals[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits