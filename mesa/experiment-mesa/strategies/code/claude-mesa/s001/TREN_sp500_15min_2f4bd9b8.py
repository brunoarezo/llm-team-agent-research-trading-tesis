import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_len": (300, 650, "int"),
    "trail_atr": (4.0, 16.0, "float"),
    "atr_len": (30, 130, "int"),
}

LOOKBACK = 240
FRACTION = 0.95


def indicators(df, mom_len, trail_atr, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    mom = close / close.shift(mom_len) - 1.0

    non_positive = (mom <= 0).astype(float)
    frac_non_positive = non_positive.rolling(window=LOOKBACK, min_periods=LOOKBACK).sum() / LOOKBACK

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_len, adjust=False, min_periods=atr_len).mean()

    out = pd.DataFrame(index=df.index)
    out["mom"] = mom
    out["frac_non_positive_prev"] = frac_non_positive.shift(1)
    out["atr"] = atr
    return out


def generate_signals(df, mom_len, trail_atr, atr_len):
    close = df["close"]
    ind = indicators(df, mom_len, trail_atr, atr_len)
    mom = ind["mom"]
    frac_prev = ind["frac_non_positive_prev"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_cond = (mom > 0) & (frac_prev >= FRACTION)

    in_position = False
    max_close = -np.inf

    mom_vals = mom.to_numpy()
    frac_vals = frac_prev.to_numpy()
    atr_vals = atr.to_numpy()
    close_vals = close.to_numpy()
    entry_cond_vals = entry_cond.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for t in range(n):
        c = close_vals[t]
        a = atr_vals[t]

        if in_position:
            if np.isnan(c):
                continue
            if c > max_close:
                max_close = c
            if not np.isnan(a) and c <= (max_close - trail_atr * a):
                exits_arr[t] = True
                in_position = False
                max_close = -np.inf
        else:
            if entry_cond_vals[t]:
                entries_arr[t] = True
                in_position = True
                max_close = c if not np.isnan(c) else -np.inf

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits