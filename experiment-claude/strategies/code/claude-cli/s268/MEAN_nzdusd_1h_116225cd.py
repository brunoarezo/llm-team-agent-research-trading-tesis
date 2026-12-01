import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (20, 80, "int"),
    "ret_umbral": (1.0, 3.5, "float"),
    "vol_umbral": (0.3, 0.9, "float"),
    "ma_n": (10, 60, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, vol_n, ret_umbral, vol_umbral, ma_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret = close / close.shift(1) - 1
    ret_std = ret.rolling(vol_n).std()
    ret_z = ret / ret_std

    vol_avg = volume.rolling(vol_n).mean()
    vol_rel = volume / vol_avg

    ma = close.rolling(ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["ret_z"] = ret_z
    out["vol_rel"] = vol_rel
    out["ma"] = ma
    return out


def generate_signals(df, vol_n, ret_umbral, vol_umbral, ma_n, hold_max):
    close = df["close"]
    ind = indicators(df, vol_n, ret_umbral, vol_umbral, ma_n, hold_max)

    cond_ret = ind["ret_z"] < -ret_umbral
    cond_vol = ind["vol_rel"] < vol_umbral
    cond_ma = close < ind["ma"]

    raw_entry = (cond_ret & cond_vol & cond_ma).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    ref_close = np.nan

    close_vals = close.values
    raw_entry_vals = raw_entry.values
    n = len(df)

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                ref_close = close_vals[i - 1] if i - 1 >= 0 else close_vals[i]
        else:
            bars_held = i - entry_idx
            if close_vals[i] > ref_close or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                ref_close = np.nan

    return entries, exits