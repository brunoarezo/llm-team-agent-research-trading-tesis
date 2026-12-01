import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_n": (2, 8, "int"),
    "atr_n": (7, 30, "int"),
    "drop_k": (1.0, 4.0, "float"),
    "hold_n": (3, 30, "int"),
}


def indicators(df, drop_n, atr_n, drop_k, hold_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    ref_close = close.shift(drop_n)
    R = (close - ref_close) / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["R"] = R
    out["R_prev"] = R.shift(1)
    out["low_prev"] = low.shift(1)
    out["open_close_diff"] = close - open_
    out["close_ref_pre_drop"] = close.shift(drop_n + 1)
    return out


def generate_signals(df, drop_n, atr_n, drop_k, hold_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    ind = indicators(df, drop_n, atr_n, drop_k, hold_n)
    R_prev = ind["R_prev"]
    low_prev = ind["low_prev"]

    liquidation = R_prev < -drop_k
    no_new_low = low >= low_prev
    reabsorbed = close > open_

    entries = (liquidation & no_new_low & reabsorbed).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    pre_drop_close_arr = ind["close_ref_pre_drop"].to_numpy()

    in_position = False
    pos_entry_i = -1
    target_close = np.nan
    stop_low = np.nan

    entry_set = set(entry_idx.tolist())

    for i in range(n):
        if in_position:
            bars_held = i - pos_entry_i
            hit_target = (not np.isnan(target_close)) and close_arr[i] > target_close
            hit_stop = close_arr[i] < stop_low
            timed_out = bars_held >= hold_n
            if hit_target or hit_stop or timed_out:
                exits.iat[i] = True
                in_position = False

        if (not in_position) and (i in entry_set):
            in_position = True
            pos_entry_i = i
            target_close = pre_drop_close_arr[i]
            stop_low = low_arr[i]

    return entries, exits