import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lag_mult": (0.3, 2.0, "float"),
    "tgt_mult": (0.3, 2.0, "float"),
    "stop_mult": (0.5, 3.0, "float"),
}

MOVE_PCT = 0.004663


def indicators(df, lag_mult, tgt_mult, stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    tp = (high + low + close) / 3.0

    tp_shift1 = tp.shift(1)
    tp_shift2 = tp.shift(2)
    mp = (tp_shift2 + tp_shift1) / 2.0

    entry_threshold = mp * (1 - lag_mult * MOVE_PCT)

    hours = df.index.hour
    hour_mask = pd.Series(hours, index=df.index) == 20

    out = pd.DataFrame(index=df.index)
    out["tp"] = tp
    out["mp"] = mp
    out["entry_threshold"] = entry_threshold
    out["hour_mask"] = hour_mask.astype(float)
    out["close"] = close
    return out


def generate_signals(df, lag_mult, tgt_mult, stop_mult):
    close = df["close"]
    n = len(df)

    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    tp_shift1 = tp.shift(1)
    tp_shift2 = tp.shift(2)
    mp = (tp_shift2 + tp_shift1) / 2.0

    entry_threshold = mp * (1 - lag_mult * MOVE_PCT)

    hours = df.index.hour
    hour20_mask = (hours == 20)
    hour22_mask = (hours == 22)

    entry_cond = hour20_mask & (close.values <= entry_threshold.values) & mp.notna().values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    hour22_arr = hour22_mask

    in_position = False
    entry_price = np.nan

    for i in range(n):
        if in_position:
            price = close_vals[i]
            tgt_price = entry_price * (1 + tgt_mult * MOVE_PCT)
            stop_price = entry_price * (1 - stop_mult * MOVE_PCT)

            hit_target = price >= tgt_price
            hit_stop = price <= stop_price
            is_last_block = hour22_arr[i]

            if hit_target or hit_stop or is_last_block:
                exits[i] = True
                in_position = False
                entry_price = np.nan
            continue

        if entry_cond[i]:
            entries[i] = True
            in_position = True
            entry_price = close_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s