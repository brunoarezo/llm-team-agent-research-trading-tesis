import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_bars": (10, 60, "int"),
    "entry_sigma": (1.5, 4.0, "float"),
    "hold_bars": (2, 40, "int"),
}


def indicators(df, vol_bars, entry_sigma, hold_bars):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    sigma = log_ret.rolling(window=vol_bars, min_periods=vol_bars).std()

    z = log_ret / sigma

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df, vol_bars, entry_sigma, hold_bars):
    ind = indicators(df, vol_bars, entry_sigma, hold_bars)
    z = ind["z"]

    entries = z < -entry_sigma
    entries = entries.fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)

    n = len(df)
    exit_positions = entry_idx + hold_bars
    valid = exit_positions < n
    exit_positions = exit_positions[valid]

    exits_arr = np.zeros(n, dtype=bool)
    exits_arr[exit_positions] = True
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits