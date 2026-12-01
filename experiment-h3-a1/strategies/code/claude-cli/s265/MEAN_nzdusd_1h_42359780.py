import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "act_max": (0.5, 1.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_n, z_entry, z_exit, act_max, hold_max):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(ma_n).mean()
    sd = close.rolling(ma_n).std()
    z = (close - ma) / sd.replace(0, np.nan)

    vol_ma60 = volume.rolling(60).mean()
    act = volume / vol_ma60.replace(0, np.nan)

    struct_min = close.rolling(250).min()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["z"] = z
    out["act"] = act
    out["struct_min"] = struct_min
    return out


def generate_signals(df, ma_n, z_entry, z_exit, act_max, hold_max):
    ind = indicators(df, ma_n, z_entry, z_exit, act_max, hold_max)

    z_prev = ind["z"].shift(1)
    act_prev = ind["act"].shift(1)
    close_prev = df["close"].shift(1)
    struct_min_prev = ind["struct_min"].shift(1)

    entries_raw = (
        (z_prev <= -z_entry)
        & (act_prev <= act_max)
        & (close_prev > struct_min_prev)
    ).fillna(False)

    exit_condition_raw = (z_prev >= -z_exit).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries_raw.to_numpy()
    exit_cond_arr = exit_condition_raw.to_numpy()
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_cond_arr[i] or bars_in_trade >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits