import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_window": (5, 60, "int"),
    "atr_pct_max": (0.5, 1.0, "float"),
    "hold_bars": (1, 5, "int"),
}


def _is_session_end(idx):
    # True on the bar immediately before the calendar day changes
    # (i.e. the last bar of the current trading day).
    day = idx.normalize()
    next_day = np.empty(len(day), dtype=bool)
    if len(day) > 1:
        next_day[:-1] = day.values[:-1] != day.values[1:]
    next_day[-1] = True
    return pd.Series(next_day, index=idx)


def _is_session_start(idx):
    # True on the first bar of each calendar day.
    day = idx.normalize()
    first = np.empty(len(day), dtype=bool)
    if len(day) > 1:
        first[1:] = day.values[1:] != day.values[:-1]
    first[0] = True
    return pd.Series(first, index=idx)


def indicators(df, atr_window, atr_pct_max, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean()
    atr_ratio = atr / close

    hist_window = atr_window * 20
    # Expanding-but-capped historical percentile rank computed only on
    # past values (no lookahead): rolling quantile over trailing history.
    atr_ratio_threshold = atr_ratio.rolling(
        window=hist_window, min_periods=atr_window
    ).quantile(atr_pct_max)

    session_end = _is_session_end(df.index)
    session_start = _is_session_start(df.index)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_ratio": atr_ratio,
            "atr_ratio_threshold": atr_ratio_threshold,
            "session_end": session_end,
            "session_start": session_start,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_window, atr_pct_max, hold_bars):
    ind = indicators(df, atr_window, atr_pct_max, hold_bars)

    session_end = ind["session_end"].fillna(False).astype(bool)
    session_start = ind["session_start"].fillna(False).astype(bool)

    vol_ok = ind["atr_ratio"] <= ind["atr_ratio_threshold"]
    vol_ok = vol_ok.fillna(False)

    entries = (session_end & vol_ok).fillna(False)

    # Exit hold_bars session-start bars after entry. Walk forward from
    # each entry counting session-start occurrences without using
    # future shifts beyond what's needed to mark fixed-horizon exits.
    n = len(df)
    exits = pd.Series(False, index=df.index)
    start_positions = np.flatnonzero(session_start.values)

    entry_positions = np.flatnonzero(entries.values)
    for pos in entry_positions:
        # find session-start positions strictly after pos
        later = start_positions[start_positions > pos]
        if len(later) >= hold_bars:
            exit_pos = later[hold_bars - 1]
            exits.iloc[exit_pos] = True

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits