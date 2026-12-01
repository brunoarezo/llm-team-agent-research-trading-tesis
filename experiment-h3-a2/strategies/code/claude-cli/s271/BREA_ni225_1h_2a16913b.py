import pandas as pd
import numpy as np

PARAM_SPACE = {
    "open_bars": (2, 8, "int"),
    "session_length": (4, 10, "int"),
    "range_lookback": (10, 90, "int"),
    "range_pctile_threshold": (0.5, 0.95, "float"),
    "max_entry_bar_frac": (0.2, 0.9, "float"),
}


def _pct_rank_last(arr):
    last = arr[-1]
    if np.isnan(last):
        return np.nan
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return np.nan
    return float(np.mean(valid <= last))


def _session_fields(df, open_bars, session_length, range_lookback):
    session_key = df.index.normalize()

    bar_num = df.groupby(session_key).cumcount()

    in_window = bar_num < open_bars
    high_win = df["high"].where(in_window)
    low_win = df["low"].where(in_window)

    # Cumulative max/min inside the opening window only (strictly causal:
    # each value uses only rows up to and including the current one).
    or_high = high_win.groupby(session_key).cummax()
    or_low = low_win.groupby(session_key).cummin()

    # Forward-fill within the session so the finished range is carried
    # through the rest of the session without ever looking ahead.
    or_high = or_high.groupby(session_key).ffill()
    or_low = or_low.groupby(session_key).ffill()

    or_mid = (or_high + or_low) / 2.0
    or_width = or_high - or_low

    # Value of the opening-range width exactly at the bar where the window
    # closes (NaN everywhere else), then broadcast forward in time only.
    window_close_mask = bar_num == (open_bars - 1)
    width_at_close = or_width.where(window_close_mask)

    # One observation per session, in chronological order, containing only
    # information that is fully known at the moment the window closes.
    session_width_points = width_at_close.dropna()

    min_periods = max(3, int(range_lookback * 0.3))
    pct_rank_series = session_width_points.rolling(
        window=range_lookback, min_periods=min_periods
    ).apply(_pct_rank_last, raw=True)

    # Broadcast each session's percentile rank forward to every subsequent
    # bar (never backward), so no bar ever sees a value computed from a
    # session that has not finished yet.
    range_pctile = pct_rank_series.reindex(df.index).ffill()

    return bar_num, or_high, or_low, or_mid, or_width, range_pctile


def indicators(df, open_bars, session_length, range_lookback, range_pctile_threshold, max_entry_bar_frac):
    bar_num, or_high, or_low, or_mid, or_width, range_pctile = _session_fields(
        df, open_bars, session_length, range_lookback
    )

    out = pd.DataFrame(index=df.index)
    out["bar_num"] = bar_num.astype(float)
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["or_mid"] = or_mid
    out["or_width"] = or_width
    out["range_pctile"] = range_pctile
    return out


def generate_signals(df, open_bars, session_length, range_lookback, range_pctile_threshold, max_entry_bar_frac):
    bar_num, or_high, or_low, or_mid, or_width, range_pctile = _session_fields(
        df, open_bars, session_length, range_lookback
    )

    span = max(1, session_length - open_bars)
    max_entry_bar = open_bars + int(round(max(0.0, min(1.0, max_entry_bar_frac)) * span))
    max_entry_bar = min(max(max_entry_bar, open_bars + 1), session_length)

    window_closed = bar_num >= open_bars
    within_entry_window = bar_num < max_entry_bar
    range_ok = range_pctile <= range_pctile_threshold
    breakout = df["close"] > or_high

    entries = window_closed & within_entry_window & range_ok & breakout
    entries = entries.fillna(False).astype(bool)

    session_end = bar_num == (session_length - 1)
    midpoint_breach = window_closed & (df["close"] < or_mid)

    exits = session_end | midpoint_breach
    exits = exits.fillna(False).astype(bool)

    return entries, exits