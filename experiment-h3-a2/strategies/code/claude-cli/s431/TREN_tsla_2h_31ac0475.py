import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_len": (3, 24, "int"),
    "vol_len": (20, 150, "int"),
    "entry_thresh": (0.3, 2.5, "float"),
    "hold_max": (2, 18, "int"),
}


def indicators(df, mom_len, vol_len, entry_thresh, hold_max):
    open_ = df["open"]
    close = df["close"]

    r_intra = close / open_ - 1.0

    sum_intra = r_intra.rolling(window=mom_len, min_periods=mom_len).sum()
    vol_intra = r_intra.rolling(window=vol_len, min_periods=vol_len).std()

    signal = sum_intra / vol_intra.replace(0.0, np.nan)

    bar_up = close > open_

    out = pd.DataFrame(
        {
            "r_intra": r_intra,
            "sum_intra": sum_intra,
            "vol_intra": vol_intra,
            "signal": signal,
            "bar_up": bar_up.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, mom_len, vol_len, entry_thresh, hold_max):
    ind = indicators(df, mom_len, vol_len, entry_thresh, hold_max)
    signal = ind["signal"]
    bar_up = ind["bar_up"] > 0.5

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = signal.notna()

    entry_cond = valid & (signal > entry_thresh) & bar_up
    reversal_cond = valid & (signal < 0.0)

    in_position = False
    bars_held = 0

    sig_vals = signal.values
    entry_vals = entry_cond.values
    reversal_vals = reversal_cond.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for t in range(n):
        if in_position:
            bars_held += 1
            if reversal_vals[t] or bars_held >= hold_max:
                exits_arr[t] = True
                in_position = False
                bars_held = 0
        else:
            if entry_vals[t]:
                entries_arr[t] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits