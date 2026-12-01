import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (10, 20, "int"),
    "exit_hour": (10, 20, "int"),
    "vol_window": (6, 60, "int"),
    "vol_pct": (40, 90, "float"),
}


def _realized_vol(df, vol_window):
    log_ret = np.log(df["close"] / df["close"].shift(1))
    vol = log_ret.rolling(window=vol_window, min_periods=vol_window).std()
    return vol


def _vol_percentile_rank(vol, lookback=500):
    def pct_rank(window):
        arr = window.values
        last = arr[-1]
        if np.isnan(last):
            return np.nan
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            return np.nan
        return 100.0 * (valid <= last).sum() / len(valid)

    min_p = min(lookback, 20)
    rank = vol.rolling(window=lookback, min_periods=min_p).apply(pct_rank, raw=False)
    return rank


def indicators(df, entry_hour, exit_hour, vol_window, vol_pct):
    vol = _realized_vol(df, vol_window)
    vol_rank = _vol_percentile_rank(vol, lookback=500)

    hours = pd.Series(df.index.hour, index=df.index)
    is_entry_hour = (hours == entry_hour)
    is_exit_hour = (hours == exit_hour)

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = vol
    out["vol_percentile_rank"] = vol_rank
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["is_exit_hour"] = is_exit_hour.astype(float)
    return out


def generate_signals(df, entry_hour, exit_hour, vol_window, vol_pct):
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ind = indicators(df, entry_hour, exit_hour, vol_window, vol_pct)
    vol_rank = ind["vol_percentile_rank"]
    hours = pd.Series(df.index.hour, index=df.index)
    dates = pd.Series(df.index.date, index=df.index)

    is_entry_hour = hours == entry_hour
    is_exit_hour = hours == exit_hour

    # Candidate entry condition: entry hour bar, low-vol regime (below vol_pct percentile),
    # and valid (non-nan) vol rank.
    low_vol_regime = vol_rank < vol_pct
    entry_candidate = is_entry_hour & low_vol_regime & vol_rank.notna()

    in_position = False
    last_entry_date = None
    entry_idx = None

    idx_arr = df.index
    entry_candidate_arr = entry_candidate.values
    is_exit_hour_arr = is_exit_hour.values
    dates_arr = dates.values

    for i in range(n):
        if in_position:
            # Look for the exit: first bar at/after entry with exit hour matching,
            # occurring on a later bar than entry (next session).
            if is_exit_hour_arr[i] and i > entry_idx:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
            elif i == n - 1 and in_position:
                # Force close at last available bar if nothing else triggered.
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
            continue

        if entry_candidate_arr[i]:
            current_date = dates_arr[i]
            if last_entry_date is not None and current_date == last_entry_date:
                continue
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            last_entry_date = current_date

    # If exit coincides with an entry candidate bar (shouldn't trigger new entry same bar),
    # ensure no simultaneous entry+exit on same bar.
    overlap = entries & exits
    if overlap.any():
        exits = exits & ~overlap

    return entries, exits