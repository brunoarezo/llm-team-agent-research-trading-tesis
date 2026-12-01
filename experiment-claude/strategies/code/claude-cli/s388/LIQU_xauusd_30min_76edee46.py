import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "drop_k": (0.5, 3.0, "float"),
    "vacuum_max": (0.4, 1.5, "float"),
    "hold_max": (2, 30, "int"),
}


def indicators(df, atr_len, drop_k, vacuum_max, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    act_avg = volume.shift(1).rolling(atr_len, min_periods=atr_len).mean()
    act = volume / act_avg

    drop = prev_close - low
    drop_norm = drop / atr

    bar_range = high - low
    close_pos = (close - low) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["act"] = act
    out["drop"] = drop
    out["drop_norm"] = drop_norm
    out["close_pos"] = close_pos
    out["prev_close"] = prev_close

    return out


def generate_signals(df, atr_len, drop_k, vacuum_max, hold_max):
    ind = indicators(df, atr_len, drop_k, vacuum_max, hold_max)

    drop_norm = ind["drop_norm"]
    act = ind["act"]
    close_pos = ind["close_pos"]
    prev_close = ind["prev_close"]
    close = df["close"]

    cond_drop = drop_norm > drop_k
    cond_vacuum = act < vacuum_max
    cond_absorption = close_pos > 0.5

    valid = drop_norm.notna() & act.notna() & close_pos.notna()

    entries = cond_drop & cond_vacuum & cond_absorption & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    recovery_level = np.nan

    close_vals = close.values
    prev_close_vals = prev_close.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close_vals[i] > recovery_level or bars_held >= hold_max:
                exits_vals[i] = True
                in_position = False
                entry_idx = -1
                recovery_level = np.nan
                continue

        if not in_position and entries_vals[i]:
            in_position = True
            entry_idx = i
            recovery_level = prev_close_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits