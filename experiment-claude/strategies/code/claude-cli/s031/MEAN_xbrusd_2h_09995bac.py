import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "med_n": (5, 30, "int"),
    "k_ent": (0.5, 3.0, "float"),
    "low_frac": (0.15, 0.5, "float"),
    "hold_n": (2, 20, "int"),
}


def indicators(df, atr_n, med_n, k_ent, low_frac, hold_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    close_prev = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - close_prev).abs(),
            (low - close_prev).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    med_raw = close.rolling(med_n, min_periods=med_n).median()
    med = med_raw.shift(1)

    eps = 1e-9
    bar_range = high - low
    close_pos = (close - low) / (bar_range + eps)

    dist = (med - close) / (atr + eps)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["med"] = med
    out["close_pos"] = close_pos
    out["dist_norm"] = dist
    out["bearish_bar"] = (close < open_).astype(float)
    return out


def generate_signals(df, atr_n, med_n, k_ent, low_frac, hold_n):
    ind = indicators(df, atr_n, med_n, k_ent, low_frac, hold_n)

    close = df["close"]
    open_ = df["open"]

    dist_ok = ind["dist_norm"] > k_ent
    bearish = close < open_
    lower_third = ind["close_pos"] < low_frac

    valid = ind["atr"].notna() & ind["med"].notna()

    entries = dist_ok & bearish & lower_third & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    med_vals = ind["med"].values
    close_vals = close.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = (
                not np.isnan(med_vals[i]) and close_vals[i] >= med_vals[i]
            )
            timed_out = bars_held >= hold_n
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                continue

        if not in_position and entries_vals[i]:
            in_position = True
            entry_idx = i

    return entries, exits