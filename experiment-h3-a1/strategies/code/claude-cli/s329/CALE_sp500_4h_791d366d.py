import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hold_bars": (3, 12, "int"),
    "bars_per_week": (25, 35, "int"),
}


def _week_start_flags(df, bars_per_week):
    n = len(df)
    idx = np.arange(n)
    is_week_start = (idx % bars_per_week) == 0
    return is_week_start


def indicators(df, hold_bars, bars_per_week):
    close = df["close"]
    n = len(df)

    is_week_start = _week_start_flags(df, bars_per_week)

    week_id = (np.arange(n) // bars_per_week).astype(int)
    week_id_series = pd.Series(week_id, index=df.index)

    prev_week_close = pd.Series(index=df.index, dtype=float)
    last_close_by_week = close.groupby(week_id_series).transform("last")

    prev_week_last_close = pd.Series(np.nan, index=df.index)
    unique_weeks = np.unique(week_id)
    week_last_close_map = {}
    for w in unique_weeks:
        mask = week_id == w
        week_last_close_map[w] = close.values[mask][-1]

    prev_close_vals = np.full(n, np.nan)
    for i in range(n):
        w = week_id[i]
        if w - 1 in week_last_close_map and (w - 1) < w:
            prev_close_vals[i] = week_last_close_map[w - 1]
    prev_week_close = pd.Series(prev_close_vals, index=df.index)

    week_start_close = pd.Series(np.nan, index=df.index)
    week_start_close_map = {}
    for w in unique_weeks:
        mask = week_id == w
        week_start_close_map[w] = close.values[mask][0]
    wsc_vals = np.array([week_start_close_map[w] for w in week_id])
    week_start_close = pd.Series(wsc_vals, index=df.index)

    prev_week_return = (week_start_close / prev_week_close) - 1.0

    out = pd.DataFrame(index=df.index)
    out["is_week_start"] = is_week_start
    out["prev_week_close"] = prev_week_close
    out["week_start_close"] = week_start_close
    out["prev_week_return"] = prev_week_return
    out["week_id"] = week_id_series
    return out


def generate_signals(df, hold_bars, bars_per_week):
    close = df["close"]
    n = len(df)

    ind = indicators(df, hold_bars, bars_per_week)

    is_week_start = ind["is_week_start"].values
    prev_week_return = ind["prev_week_return"].values
    prev_week_close = ind["prev_week_close"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_condition = is_week_start & (prev_week_return < 0) & ~np.isnan(prev_week_return)
    entries[entry_condition] = True

    close_vals = close.values

    for i in np.where(entry_condition)[0]:
        target_close = prev_week_close[i]
        exit_idx = None
        max_j = min(n - 1, i + hold_bars)
        for j in range(i + 1, max_j + 1):
            if close_vals[j] > target_close:
                exit_idx = j
                break
        if exit_idx is None:
            exit_idx = max_j
        if exit_idx > i:
            exits[exit_idx] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s