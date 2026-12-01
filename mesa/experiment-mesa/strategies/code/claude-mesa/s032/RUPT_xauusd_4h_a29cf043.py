import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (40, 120, "int"),
    "q_hi": (0.75, 0.95, "float"),
    "v_mult": (1.2, 2.4, "float"),
    "hold_max": (3, 12, "int"),
}


def indicators(df, N, q_hi, v_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    hour = df.index.hour

    L = close.rolling(N).quantile(q_hi).shift(1)
    M = close.rolling(N).quantile(0.50).shift(1)

    vref = pd.Series(np.nan, index=df.index)
    for h in np.unique(hour):
        mask = hour == h
        idx = np.where(mask)[0]
        vol_h = volume.iloc[idx]
        vref_h = vol_h.rolling(60).median().shift(1)
        vref.iloc[idx] = vref_h.values

    out = pd.DataFrame(index=df.index)
    out["L"] = L
    out["M"] = M
    out["vref"] = vref
    out["hour"] = hour
    return out


def generate_signals(df, N, q_hi, v_mult, hold_max):
    close = df["close"]
    volume = df["volume"]
    ind = indicators(df, N, q_hi, v_mult, hold_max)

    L = ind["L"]
    M = ind["M"]
    vref = ind["vref"]
    hour = ind["hour"]

    n = len(df)
    tradable = (hour != 0).to_numpy()

    above = (close > L).to_numpy()
    above_prev = np.empty(n, dtype=bool)
    above_prev[0] = False
    above_prev[1:] = above[:-1]
    first_conquest = above & (~above_prev)

    vol_ok = (volume.to_numpy() > v_mult * vref.to_numpy())
    vol_ok = np.where(np.isnan(vref.to_numpy()), False, vol_ok)

    valid = ~(L.isna() | M.isna() | vref.isna()).to_numpy()

    entry_cond = tradable & first_conquest & vol_ok & valid

    close_arr = close.to_numpy()
    M_arr = M.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for t in range(n):
        if not in_position:
            if entry_cond[t]:
                entries[t] = True
                in_position = True
                entry_idx = t
        else:
            if not tradable[t]:
                continue
            bars_held = t - entry_idx
            structural_break = (not np.isnan(M_arr[t])) and (close_arr[t] < M_arr[t])
            if bars_held >= hold_max or structural_break:
                exits[t] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits