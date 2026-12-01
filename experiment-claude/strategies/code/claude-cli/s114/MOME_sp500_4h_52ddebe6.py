import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_n": (10, 60, "int"),
    "pos_thr": (0.55, 0.95, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "mom_lag": (5, 30, "int"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, range_n, pos_thr, vol_mult, mom_lag, max_hold):
    high_max = df["high"].rolling(range_n).max()
    low_min = df["low"].rolling(range_n).min()
    rng = (high_max - low_min).replace(0, np.nan)

    pos = (df["close"] - low_min) / rng

    vol_mean = df["volume"].rolling(range_n).mean().replace(0, np.nan)
    vol_ratio = df["volume"] / vol_mean

    mom = df["close"] - df["close"].shift(mom_lag)

    out = pd.DataFrame(
        {
            "pos": pos,
            "vol_ratio": vol_ratio,
            "mom": mom,
        },
        index=df.index,
    )
    return out


def generate_signals(df, range_n, pos_thr, vol_mult, mom_lag, max_hold):
    ind = indicators(df, range_n, pos_thr, vol_mult, mom_lag, max_hold)
    pos = ind["pos"]
    vol_ratio = ind["vol_ratio"]
    mom = ind["mom"]

    entry_cond = (pos > pos_thr) & (vol_ratio < vol_mult) & (mom > 0)
    entry_cond = entry_cond.fillna(False)

    exit_cond_pos = (pos < 0.5).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_arr = entry_cond.to_numpy()
    exit_pos_arr = exit_cond_pos.to_numpy()
    entries_arr = entries.to_numpy().copy()
    exits_arr = exits.to_numpy().copy()

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_pos_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits