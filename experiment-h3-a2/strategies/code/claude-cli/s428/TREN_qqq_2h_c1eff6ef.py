import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mom_len": (10, 100, "int"),
    "ema_len": (15, 150, "int"),
    "exit_mom_len": (3, 30, "int"),
    "min_hold": (2, 25, "int"),
}


def indicators(df, mom_len, ema_len, exit_mom_len, min_hold):
    close = df["close"]

    entry_mom = close / close.shift(mom_len) - 1.0
    ema = close.ewm(span=ema_len, adjust=False).mean()
    exit_mom = close / close.shift(exit_mom_len) - 1.0

    above_ema = close > ema
    below_ema = close < ema

    out = pd.DataFrame(index=df.index)
    out["entry_mom"] = entry_mom
    out["ema"] = ema
    out["exit_mom"] = exit_mom
    out["above_ema"] = above_ema.astype(float)
    out["below_ema"] = below_ema.astype(float)
    out["close"] = close
    return out


def generate_signals(df, mom_len, ema_len, exit_mom_len, min_hold):
    close = df["close"]
    n = len(df)

    entry_mom = close / close.shift(mom_len) - 1.0
    ema = close.ewm(span=ema_len, adjust=False).mean()
    exit_mom = close / close.shift(exit_mom_len) - 1.0

    entry_cond = (entry_mom > 0) & (close > ema)
    exit_cond_raw = (exit_mom < 0) & (close < ema)

    entry_cond = entry_cond.fillna(False)
    exit_cond_raw = exit_cond_raw.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    entry_vals = entry_cond.to_numpy()
    exit_vals = exit_cond_raw.to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            if bars_since_entry >= min_hold and exit_vals[i]:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits