import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_ratio": (0.4, 1.0, "float"),
    "range_n": (10, 60, "int"),
    "hold_bars": (1, 4, "int"),
    "session_start_hour": (8, 10, "int"),
}


def _session_range_series(df, session_start_hour):
    idx = df.index
    hours = idx.hour
    session_close_hour = 16

    is_session = (hours >= session_start_hour) & (hours < session_close_hour)

    day = pd.Series(idx.normalize(), index=idx)

    high_masked = df["high"].where(is_session)
    low_masked = df["low"].where(is_session)

    day_high = high_masked.groupby(day).cummax()
    day_low = low_masked.groupby(day).cummin()

    is_close_bar = hours == (session_close_hour - 1)

    day_range = (day_high - day_low) / df["close"]
    day_range = day_range.where(is_close_bar & is_session)

    return day_range, is_close_bar & is_session


def indicators(df, range_ratio, range_n, hold_bars, session_start_hour):
    day_range, is_close_bar = _session_range_series(df, session_start_hour)

    range_on_closes = day_range.where(is_close_bar)
    range_ffilled = range_on_closes.ffill()

    range_at_closes_only = range_ffilled.where(is_close_bar)
    median_prior_range = (
        range_at_closes_only.shift(1).rolling(window=range_n, min_periods=range_n).median()
    )
    median_prior_range = median_prior_range.ffill()

    threshold = median_prior_range * range_ratio

    out = pd.DataFrame(index=df.index)
    out["session_range_rel"] = range_ffilled
    out["median_prior_range"] = median_prior_range
    out["threshold"] = threshold
    out["is_session_close_bar"] = is_close_bar
    return out


def generate_signals(df, range_ratio, range_n, hold_bars, session_start_hour):
    ind = indicators(df, range_ratio, range_n, hold_bars, session_start_hour)

    is_close_bar = ind["is_session_close_bar"].fillna(False).astype(bool)

    valid = ind["session_range_rel"].notna() & ind["threshold"].notna()
    entry_condition = (ind["session_range_rel"] < ind["threshold"]) & valid & is_close_bar

    entries = entry_condition.fillna(False).astype(bool)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_arr = np.zeros(len(df), dtype=bool)
    n = len(df)
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exit_arr[exit_pos] = True

    exits = pd.Series(exit_arr, index=df.index)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits