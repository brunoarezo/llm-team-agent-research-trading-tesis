import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (10, 60, "int"),
    "n_ret": (3, 20, "int"),
    "z_ret": (0.5, 3.0, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df, n_media, n_ret, z_ret, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media = close.rolling(n_media).mean()

    ret = close.pct_change()
    std_ret = ret.rolling(n_media).std()

    ret_acum = close.pct_change(n_ret)
    z_score = ret_acum / std_ret

    rango = (high - low)
    rango_medio_ret = rango.rolling(n_ret).mean()
    rango_medio_media = rango.rolling(n_media).mean()

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["z_score"] = z_score
    out["rango_medio_ret"] = rango_medio_ret
    out["rango_medio_media"] = rango_medio_media
    return out


def generate_signals(df, n_media, n_ret, z_ret, hold_max):
    close = df["close"]
    ind = indicators(df, n_media, n_ret, z_ret, hold_max)

    cond_media = close < ind["media"]
    cond_z = ind["z_score"] < -z_ret
    cond_calma = ind["rango_medio_ret"] <= ind["rango_medio_media"]

    raw_entry = cond_media & cond_z & cond_calma
    raw_entry = raw_entry.fillna(False)

    cond_exit_media = close > ind["media"]
    cond_exit_media = cond_exit_media.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    close_vals = close.values
    entry_vals = raw_entry.values
    exit_media_vals = cond_exit_media.values
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exit_media_vals[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits