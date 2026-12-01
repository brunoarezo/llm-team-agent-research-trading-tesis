import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "k": (1.5, 3.5, "float"),
    "min_reclaim": (0.2, 0.7, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n, k, min_reclaim, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(n).mean()
    sd = close.rolling(n).std()
    lower_band = ma - k * sd

    ret3 = close.pct_change(3)

    bar_range = (high - low).replace(0, np.nan)
    reclaim = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["ret3"] = ret3
    out["bar_range"] = bar_range
    out["reclaim"] = reclaim
    out["min_reclaim"] = min_reclaim
    out["hold_max"] = hold_max
    return out


def generate_signals(df, n, k, min_reclaim, hold_max):
    close = df["close"]
    ind = indicators(df, n, k, min_reclaim, hold_max)

    below_band = close < ind["lower_band"]
    falling_3 = ind["ret3"] < 0
    reclaimed = ind["reclaim"] >= min_reclaim

    raw_entry = (below_band & falling_3 & reclaimed).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    idx = df.index
    for i in range(len(df)):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            ma_val = ind["ma"].iloc[i]
            back_above_ma = (not pd.isna(ma_val)) and (close.iloc[i] > ma_val)
            if back_above_ma or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits