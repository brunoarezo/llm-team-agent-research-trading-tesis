import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "range_mult": (1.2, 3.5, "float"),
    "close_pos": (0.15, 0.45, "float"),
    "hold_max": (3, 20, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, atr_n, range_mult, close_pos, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    atr = _atr(df, atr_n)
    bar_range = high - low
    range_ratio = bar_range / atr

    close_position = (close - low) / bar_range.replace(0, np.nan)

    is_capitulation = (range_ratio > range_mult) & (close_position < close_pos)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["close_position"] = close_position
    out["is_capitulation"] = is_capitulation.astype(float)
    return out


def generate_signals(df, atr_n, range_mult, close_pos, hold_max):
    close = df["close"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, atr_n, range_mult, close_pos, hold_max)
    is_capitulation = ind["is_capitulation"].fillna(0).astype(bool)

    # Capitulation info from bar t-1, evaluated at bar t
    cap_prev = is_capitulation.shift(1).fillna(False)
    cap_prev_close = close.shift(1)
    cap_prev_low = low.shift(1)

    entries = cap_prev & (close > cap_prev_close)
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()

    target_arr = cap_prev_close.to_numpy()
    invalid_arr = cap_prev_low.to_numpy()

    in_position = False
    position_end_idx = -1

    for i in entry_idx:
        if in_position and i <= position_end_idx:
            # already in a position from an earlier entry; skip overlapping entries
            continue

        target = target_arr[i]
        invalid_level = invalid_arr[i]

        exit_i = None
        max_j = min(n - 1, i + hold_max)
        for j in range(i + 1, max_j + 1):
            c = close_arr[j]
            if not np.isnan(target) and c >= target:
                exit_i = j
                break
            if not np.isnan(invalid_level) and c < invalid_level:
                exit_i = j
                break
        if exit_i is None:
            exit_i = max_j

        exits.iloc[exit_i] = True
        in_position = True
        position_end_idx = exit_i

    # remove entries that overlap with an already open position
    entries_arr = entries.to_numpy().copy()
    in_pos = False
    pos_end = -1
    for i in range(n):
        if in_pos:
            entries_arr[i] = False
            if i >= pos_end:
                in_pos = False
        if not in_pos and entries_arr[i]:
            # find matching exit for this entry (the earliest exit at or after i)
            in_pos = True
            future_exits = np.flatnonzero(exits.to_numpy()[i:])
            if len(future_exits) > 0:
                pos_end = i + future_exits[0]
            else:
                pos_end = n - 1

    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits