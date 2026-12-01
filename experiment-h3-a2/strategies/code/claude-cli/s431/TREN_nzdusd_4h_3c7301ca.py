import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (30, 360, "int"),
    "vol_len": (40, 320, "int"),
    "entry_z": (0.2, 1.0, "float"),
    "exit_z": (-0.3, 0.15, "float"),
    "max_hold": (30, 320, "int"),
}


def indicators(df, lookback, vol_len, entry_z, exit_z, max_hold):
    close = df["close"]

    mom = close / close.shift(lookback) - 1.0

    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(vol_len).std() * math.sqrt(vol_len)

    z = mom / vol.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["mom"] = mom
    out["vol"] = vol
    out["z"] = z
    return out


def generate_signals(df, lookback, vol_len, entry_z, exit_z, max_hold):
    ind = indicators(df, lookback, vol_len, entry_z, exit_z, max_hold)
    z = ind["z"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        valid = not np.isnan(zi)

        if in_position:
            bars_in_position += 1
            if (valid and zi < exit_z) or (bars_in_position >= max_hold):
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if valid and zi > entry_z:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0

    return entries, exits