import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "thr_pm": (0.5, 1.8, "float"),
    "seg_len": (2, 8, "int"),
}

BROKER_HOUR = 22
HOLD_BARS = 14
NORM_WINDOW = 100


def indicators(df, thr_pm, seg_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hour = df.index.hour

    rng = (high - low)
    A = rng.rolling(NORM_WINDOW, min_periods=NORM_WINDOW).mean()

    prev_close = close.shift(seg_len)
    move = (close - prev_close) / A

    is_decision_bar = pd.Series(hour == BROKER_HOUR, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["A"] = A
    out["prev_close_seg"] = prev_close
    out["move_pm"] = move
    out["is_decision_bar"] = is_decision_bar
    out["thr_pm"] = thr_pm
    return out


def generate_signals(df, thr_pm, seg_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)
    hour = df.index.hour

    rng = (high - low)
    A = rng.rolling(NORM_WINDOW, min_periods=NORM_WINDOW).mean()

    prev_close = close.shift(seg_len)
    move = (close - prev_close) / A

    is_decision_bar = (hour == BROKER_HOUR)
    has_prev = prev_close.notna() & A.notna() & (A > 0)

    raw_entry = is_decision_bar & has_prev & (move >= thr_pm)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hour_arr = hour.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    in_position = False
    exit_idx_pending = -1

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        # Handle pending exit at this bar
        if in_position and i == exit_idx_pending:
            exits_arr[i] = True
            in_position = False
            exit_idx_pending = -1

        # Evaluate entry only if not currently in position and not on hour 0 bar
        if not in_position and hour_arr[i] != 0 and raw_entry_arr[i]:
            # determine exit position: 14 bars after entry, skipping hour==0 bars
            target = i + HOLD_BARS
            exit_j = -1
            if target < n:
                if hour_arr[target] != 0:
                    exit_j = target
                else:
                    j = target + 1
                    while j < n:
                        if hour_arr[j] != 0:
                            exit_j = j
                            break
                        j += 1
            else:
                j = target
                while j < n:
                    if hour_arr[j] != 0:
                        exit_j = j
                        break
                    j += 1

            if exit_j != -1 and exit_j > i:
                entries_arr[i] = True
                in_position = True
                exit_idx_pending = exit_j

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits