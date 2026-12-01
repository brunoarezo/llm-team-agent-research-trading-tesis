import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "offset_bars": (0, 4, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_period": (5, 30, "int"),
}


def _week_start_flags(df):
    dow = df.index.dayofweek
    dow_series = pd.Series(dow, index=df.index)
    day_change = dow_series.ne(dow_series.shift(1))
    day_change.iloc[0] = True
    is_monday_day = dow_series == 0
    first_bar_of_monday = is_monday_day & day_change

    prev_dow = dow_series.shift(1)
    weekend_gap = (prev_dow > dow_series) & (~first_bar_of_monday)
    weekend_gap.iloc[0] = False

    week_start = first_bar_of_monday | weekend_gap
    return week_start


def indicators(df, offset_bars, hold_bars, stop_atr, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    week_start = _week_start_flags(df)

    out = pd.DataFrame(index=df.index)
    out["week_start_flag"] = week_start.astype(float)
    out["atr"] = atr
    out["true_range"] = tr
    return out


def generate_signals(df, offset_bars, hold_bars, stop_atr, atr_period):
    n = len(df)
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    atr_prev = atr.shift(1)

    week_start = _week_start_flags(df)
    week_start_idx = np.flatnonzero(week_start.to_numpy())

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_low_arr = low.to_numpy()
    atr_prev_arr = atr_prev.to_numpy()

    for ws_idx in week_start_idx:
        entry_idx = ws_idx + offset_bars
        if entry_idx >= n:
            continue
        if entries[entry_idx]:
            continue
        entries[entry_idx] = True

        stop_ref = entry_low_arr[entry_idx]
        atr_at_entry = atr_prev_arr[entry_idx]

        time_exit_idx = entry_idx + hold_bars
        if time_exit_idx >= n:
            time_exit_idx = n - 1

        exit_idx = time_exit_idx

        if not math.isnan(atr_at_entry):
            stop_level = stop_ref - stop_atr * atr_at_entry
            scan_end = min(entry_idx + hold_bars, n - 1)
            for j in range(entry_idx, scan_end + 1):
                if low.iat[j] < stop_level:
                    exit_idx = j
                    break

        exits[exit_idx] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s