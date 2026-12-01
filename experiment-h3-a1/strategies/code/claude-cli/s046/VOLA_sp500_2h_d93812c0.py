import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_exp": (1.2, 3.5, "float"),
    "pos_min": (0.2, 0.7, "float"),
    "hold_max": (3, 20, "int"),
}


def _true_range(df):
    close_prev = df["close"].shift(1)
    hi = pd.concat([df["high"], close_prev], axis=1).max(axis=1)
    lo = pd.concat([df["low"], close_prev], axis=1).min(axis=1)
    return hi - lo


def indicators(df, atr_n, k_exp, pos_min, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rng = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    expansion = tr / atr

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["expansion_ratio"] = expansion
    out["close_pos_in_range"] = close_pos
    out["bearish_bar"] = (df["close"] < df["open"]).astype(float)
    out["k_exp"] = k_exp
    out["pos_min"] = pos_min
    out["hold_max"] = hold_max
    return out


def generate_signals(df, atr_n, k_exp, pos_min, hold_max):
    ind = indicators(df, atr_n, k_exp, pos_min, hold_max)

    tr = ind["tr"]
    atr = ind["atr"]
    rng = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)
    bearish = df["close"] < df["open"]

    cond_expansion = tr > (k_exp * atr)
    cond_recovery = close_pos > pos_min

    raw_entry = cond_expansion & bearish & cond_recovery
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high = high[i]
                entry_low = low[i]
                bars_held = 0
        else:
            bars_held += 1
            hit_target = close[i] > entry_high
            hit_invalid = close[i] < entry_low
            hit_time = bars_held >= hold_max

            if hit_target or hit_invalid or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                entry_low = np.nan
                bars_held = 0

    return entries, exits