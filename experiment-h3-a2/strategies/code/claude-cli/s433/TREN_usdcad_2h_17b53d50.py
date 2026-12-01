import numpy as np
import pandas as pd

PARAM_SPACE = {
    "mom_len": (10, 90, "int"),
    "vol_len": (30, 200, "int"),
    "entry_z": (0.3, 2.0, "float"),
    "exit_z": (-0.5, 0.5, "float"),
    "max_hold": (10, 150, "int"),
}


def indicators(df, mom_len, vol_len, entry_z, exit_z, max_hold):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    sigma = log_ret.rolling(window=vol_len, min_periods=vol_len).std()

    raw_mom = close / close.shift(mom_len) - 1.0
    denom = sigma * np.sqrt(mom_len)
    denom = denom.replace(0.0, np.nan)
    mom_z = raw_mom / denom

    sma = close.rolling(window=mom_len, min_periods=mom_len).mean()

    out = pd.DataFrame(index=df.index)
    out["sigma"] = sigma
    out["raw_mom"] = raw_mom
    out["mom_z"] = mom_z
    out["sma"] = sma
    out["above_sma"] = (close > sma).astype(float)
    return out


def generate_signals(df, mom_len, vol_len, entry_z, exit_z, max_hold):
    ind = indicators(df, mom_len, vol_len, entry_z, exit_z, max_hold)
    close = df["close"]
    mom_z = ind["mom_z"]
    sma = ind["sma"]

    entry_cond = (mom_z >= entry_z) & (close > sma)
    exit_cond_z = mom_z <= exit_z

    entry_cond = entry_cond.fillna(False).to_numpy()
    exit_cond_z = exit_cond_z.fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_cond_z[i] or bars_held >= max_hold:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits