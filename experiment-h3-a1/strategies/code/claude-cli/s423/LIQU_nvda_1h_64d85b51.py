import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_atr": (0.25, 3.0, "float"),
    "atr_window": (5, 100, "int"),
    "min_close_pos": (0.0, 0.8, "float"),
    "hold_bars": (1, 10, "int"),
}


def _session_id(df):
    # Session changes when the calendar date of the bar changes.
    dates = pd.Series(df.index.date, index=df.index)
    prev_dates = dates.shift(1)
    new_session = dates.ne(prev_dates)
    new_session.iloc[0] = False  # no prior session to compare the very first bar to
    session_id = new_session.cumsum()
    return new_session, session_id


def indicators(df, gap_atr, atr_window, min_close_pos, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)

    # True range computed only from bars up to and including the previous one,
    # then the whole ATR series is shifted by 1 more bar so that the ATR value
    # used on the current bar never incorporates the current bar's own range.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_raw = tr.rolling(window=atr_window, min_periods=atr_window).mean()
    atr = atr_raw.shift(1)

    is_first_bar, session_id = _session_id(df)

    # Gap (prev session close -> this session's open). Positive = gap down.
    gap_down = prev_close - open_

    denom = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / denom
    close_pos = close_pos.fillna(0.5)

    out = pd.DataFrame(
        {
            "atr": atr,
            "prev_close": prev_close,
            "gap_down": gap_down,
            "gap_threshold": gap_atr * atr,
            "close_pos": close_pos,
            "is_first_bar": is_first_bar.astype(float),
            "session_id": session_id.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_atr, atr_window, min_close_pos, hold_bars):
    ind = indicators(df, gap_atr, atr_window, min_close_pos, hold_bars)

    is_first_bar = ind["is_first_bar"] > 0.5
    gap_ok = ind["gap_down"] >= ind["gap_threshold"]
    close_pos_ok = ind["close_pos"] > min_close_pos
    atr_valid = ind["atr"].notna()

    entries = (is_first_bar & gap_ok & close_pos_ok & atr_valid).fillna(False)

    n = len(df)
    session_id_vals = ind["session_id"].values
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.values)
    for i in entry_positions:
        sid = session_id_vals[i]
        target = i + int(hold_bars)
        j = min(target, n - 1)
        if session_id_vals[j] != sid:
            # Cap the exit to the last bar still belonging to the entry's own
            # regular session (never hold through the next overnight gap).
            k = i
            while k + 1 < n and session_id_vals[k + 1] == sid:
                k += 1
            j = k
        exits.iloc[j] = True

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits