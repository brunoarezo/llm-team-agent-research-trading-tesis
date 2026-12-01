import pandas as pd
import numpy as np

PARAM_SPACE = {
    "thr_pm": (0.3, 2.2, "float"),
    "seg_len": (4, 30, "int"),
}

HOLD_BARS = 14
ENTRY_HOUR = 22
AMP_WINDOW = 100


def _broker_hour(idx):
    return idx.hour


def indicators(df, thr_pm, seg_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    amp = (high - low).rolling(AMP_WINDOW, min_periods=AMP_WINDOW).mean()

    seg_close_prev = close.shift(seg_len)
    momentum = (close - seg_close_prev) / amp

    hour = pd.Series(_broker_hour(df.index), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["amp"] = amp
    out["seg_close_prev"] = seg_close_prev
    out["momentum"] = momentum
    out["hour"] = hour
    return out


def generate_signals(df, thr_pm, seg_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    amp = (high - low).rolling(AMP_WINDOW, min_periods=AMP_WINDOW).mean()
    seg_close_prev = close.shift(seg_len)
    momentum = (close - seg_close_prev) / amp

    hour = pd.Series(_broker_hour(df.index), index=df.index)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_entry_hour = hour == ENTRY_HOUR
    has_seg = seg_close_prev.notna()
    has_amp = amp.notna() & (amp > 0)
    cond = is_entry_hour & has_seg & has_amp & (momentum >= thr_pm)

    cond_vals = cond.to_numpy()
    hour_vals = hour.to_numpy()

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    in_position = False
    pending_exit_idx = -1

    for i in range(n):
        if in_position and i == pending_exit_idx:
            exits_vals[i] = True
            in_position = False
            pending_exit_idx = -1

        if not in_position and cond_vals[i]:
            entries_vals[i] = True
            in_position = True

            target = i + HOLD_BARS
            exit_idx = None
            if target < n:
                if hour_vals[target] != 0:
                    exit_idx = target
                else:
                    j = target + 1
                    while j < n:
                        if hour_vals[j] != 0:
                            exit_idx = j
                            break
                        j += 1

            if exit_idx is None:
                exit_idx = n - 1
                if exit_idx == i:
                    entries_vals[i] = False
                    in_position = False
                    continue

            pending_exit_idx = exit_idx

    if in_position and pending_exit_idx != -1 and pending_exit_idx < n:
        exits_vals[pending_exit_idx] = True

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits