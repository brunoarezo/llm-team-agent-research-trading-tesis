import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (40, 300, "int"),
    "vol_len": (10, 60, "int"),
    "z_entry": (0.05, 0.8, "float"),
    "z_exit": (-0.3, 0.2, "float"),
}


def indicators(df, ma_len, vol_len, z_entry, z_exit):
    close = df["close"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(vol_len, min_periods=vol_len).std()

    denom = vol * math.sqrt(ma_len)
    denom = denom.replace(0.0, np.nan)

    z = (close / ma - 1.0) / denom

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["vol"] = vol
    out["z"] = z
    return out


def generate_signals(df, ma_len, vol_len, z_entry, z_exit):
    ind = indicators(df, ma_len, vol_len, z_entry, z_exit)
    z = ind["z"]
    ma = ind["ma"]
    close = df["close"]

    z_prev = z.shift(1)

    entries = (z_prev <= z_entry) & (z > z_entry)
    exits = (z < z_exit) | (close < ma)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits