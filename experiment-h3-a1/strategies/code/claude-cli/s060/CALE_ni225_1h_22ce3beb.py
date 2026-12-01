import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "gap_k": (0.1, 2.0, "float"),
    "hold_n": (1, 8, "int"),
    "session_start_hour": (0, 10, "int"),
}


def _session_first_bar_mask(df, session_start_hour):
    hours = df.index.hour
    is_first = (hours == session_start_hour) & (
        pd.Series(hours, index=df.index).shift(1) != session_start_hour
    )
    is_first = is_first.fillna(False)
    return is_first


def indicators(df, atr_n, gap_k, hold_n, session_start_hour):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    is_first_bar = _session_first_bar_mask(df, session_start_hour)

    prev_session_close = close.shift(1).where(is_first_bar).ffill().shift(1)

    gap = close - prev_session_close
    gap_threshold = gap_k * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["is_session_open_bar"] = is_first_bar.astype(float)
    out["prev_session_close"] = prev_session_close
    out["gap"] = gap
    out["gap_threshold"] = gap_threshold
    out["gap_signal"] = gap - gap_threshold
    return out


def generate_signals(df, atr_n, gap_k, hold_n, session_start_hour):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, atr_n, gap_k, hold_n, session_start_hour)

    is_open_bar = ind["is_session_open_bar"] > 0.5
    entry_raw = is_open_bar & (ind["gap_signal"] > 0) & ind["prev_session_close"].notna() & ind["atr"].notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entry_raw.to_numpy())
    n = len(df)
    in_position = False
    position_end_i = -1
    entry_low = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    entry_set = set(entry_idx.tolist())
    close_vals = close.to_numpy()
    low_vals = low.to_numpy()

    i = 0
    while i < n:
        if not in_position and i in entry_set:
            entries_arr[i] = True
            in_position = True
            entry_low = low_vals[i]
            position_end_i = min(i + hold_n, n - 1)
            i += 1
            continue

        if in_position:
            stop_hit = close_vals[i] < entry_low
            time_hit = i >= position_end_i
            if stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                entry_low = np.nan
                position_end_i = -1
        i += 1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits