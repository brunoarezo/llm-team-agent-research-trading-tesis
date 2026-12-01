import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "k": (1.1, 2.5, "float"),
    "pos_min": (0.5, 0.9, "float"),
    "hold_max": (2, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr


def indicators(df, n, k, pos_min, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(n, min_periods=n).mean()
    atr_prev = atr.shift(1)

    rng = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    expanded = tr > (k * atr_prev)
    expanded_prev = expanded.shift(1)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["close_pos"] = close_pos
    out["expanded"] = expanded.astype(float)
    out["expanded_prev"] = expanded_prev.astype(float)
    return out


def generate_signals(df, n, k, pos_min, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(n, min_periods=n).mean()
    atr_prev = atr.shift(1)

    rng = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    expanded = tr > (k * atr_prev)
    expanded_prev = expanded.shift(1)

    entries = (
        expanded.fillna(False)
        & expanded_prev.fillna(False)
        & (close_pos > pos_min).fillna(False)
    )

    n_rows = len(df)
    entries_arr = entries.to_numpy()
    tr_arr = tr.to_numpy()
    atr_arr = atr.to_numpy()

    exits_arr = np.zeros(n_rows, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n_rows):
        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            continue

        if in_position:
            bars_held = i - entry_idx
            tr_below_atr = (not np.isnan(tr_arr[i])) and (not np.isnan(atr_arr[i])) and (tr_arr[i] < atr_arr[i])
            if tr_below_atr or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits