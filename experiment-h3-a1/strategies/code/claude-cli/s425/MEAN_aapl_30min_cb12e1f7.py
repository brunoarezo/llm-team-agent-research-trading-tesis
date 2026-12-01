import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.002, 0.015, "float"),
    "hold_bars": (1, 12, "int"),
    "fill_target_frac": (0.2, 1.0, "float"),
    "min_bars_into_session": (1, 5, "int"),
}


def _session_day(df):
    return pd.Series(df.index.date, index=df.index)


def indicators(df, gap_min, hold_bars, fill_target_frac, min_bars_into_session):
    day = _session_day(df)

    daily_last_close = df["close"].groupby(day).last()
    daily_first_open = df["open"].groupby(day).first()
    prev_day_last_close_by_day = daily_last_close.shift(1)
    gap_by_day = daily_first_open / prev_day_last_close_by_day - 1.0

    prev_day_last_close = day.map(prev_day_last_close_by_day)
    gap = day.map(gap_by_day)
    pos_in_day = df.groupby(day).cumcount()
    bar_up = (df["close"] > df["open"]).astype(float)
    gap_not_closed = (df["close"] < prev_day_last_close).astype(float)
    fill_threshold = prev_day_last_close * (1.0 - gap_min * (1.0 - fill_target_frac))

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap.astype(float)
    out["prev_day_last_close"] = prev_day_last_close.astype(float)
    out["pos_in_day"] = pos_in_day.astype(float)
    out["bar_up"] = bar_up
    out["gap_not_closed"] = gap_not_closed
    out["fill_threshold"] = fill_threshold.astype(float)
    return out


def generate_signals(df, gap_min, hold_bars, fill_target_frac, min_bars_into_session):
    day = _session_day(df)
    ind = indicators(df, gap_min, hold_bars, fill_target_frac, min_bars_into_session)

    target_pos = min_bars_into_session - 1
    entry_candidate = (
        (ind["pos_in_day"] == target_pos)
        & (ind["gap"] <= -gap_min)
        & (ind["bar_up"] > 0.5)
        & (ind["gap_not_closed"] > 0.5)
    )

    n = len(df)
    close = df["close"].values
    fill_threshold = ind["fill_threshold"].values
    day_codes = day.values
    entry_candidate_arr = entry_candidate.values

    row_pos = pd.Series(np.arange(n), index=df.index)
    last_idx_of_day = row_pos.groupby(day).max()
    day_to_last_idx = {k: v for k, v in last_idx_of_day.items()}

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if entry_candidate_arr[i]:
            entries_arr[i] = True
            last_idx = day_to_last_idx[day_codes[i]]
            exit_idx = None
            bars_held = 0
            for j in range(i + 1, last_idx + 1):
                bars_held += 1
                if close[j] >= fill_threshold[j]:
                    exit_idx = j
                    break
                if bars_held >= hold_bars:
                    exit_idx = j
                    break
                if j == last_idx:
                    exit_idx = j
                    break
            if exit_idx is None:
                exit_idx = last_idx
            exits_arr[exit_idx] = True
            i = exit_idx + 1
        else:
            i += 1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits