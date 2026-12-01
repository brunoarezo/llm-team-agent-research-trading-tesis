import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (-1.0, 1.0, "float"),
    "act_max": (0.3, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n, z_in, z_out, act_max, hold_max):
    close = df["close"]
    volume = df["volume"]

    media = close.rolling(n).mean()
    desv = close.rolling(n).std()
    z = (close - media) / desv.replace(0, np.nan)

    vol_media = volume.rolling(n).mean()
    act = volume / vol_media.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["act"] = act
    return out


def generate_signals(df, n, z_in, z_out, act_max, hold_max):
    ind = indicators(df, n, z_in, z_out, act_max, hold_max)
    z = ind["z"]
    act = ind["act"]

    valid = z.notna() & act.notna()

    entry_cond = (z <= -z_in) & (act <= act_max) & valid
    exit_trend_cond = (z <= -(z_in + 1.5)) & valid
    exit_meanrev_cond = (z >= z_out) & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entry_arr = entry_cond.to_numpy()
    exit_trend_arr = exit_trend_cond.to_numpy()
    exit_meanrev_arr = exit_meanrev_cond.to_numpy()

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            do_exit = exit_meanrev_arr[i] or exit_trend_arr[i] or (bars_in_pos >= hold_max)
            if do_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits