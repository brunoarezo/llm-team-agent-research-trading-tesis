import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_hi": (6, 30, "int"),
    "m": (0.05, 0.5, "float"),
    "c_lo": (0.4, 1.0, "float"),
    "c_hi": (1.2, 2.5, "float"),
    "h": (2, 6, "int"),
}


def _atr(df, length=20):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(length, min_periods=length).mean()


def _session_info(df):
    idx = df.index
    session_id = pd.Series(idx.date, index=idx)
    session_id = session_id.astype(str)
    grp = session_id.groupby(session_id)
    bar_in_session = session_id.groupby(session_id).cumcount()
    session_size = session_id.map(session_id.value_counts())
    is_first_of_session = bar_in_session == 0
    is_last_of_session = bar_in_session == (session_size - 1)
    return bar_in_session, is_last_of_session, is_first_of_session


def indicators(df, n_hi, m, c_lo, c_hi, h):
    atr20 = _atr(df, 20)

    high_prev = df["high"].shift(1)
    low_prev = df["low"].shift(1)
    close_prev = df["close"].shift(1)

    roll_max_high = high_prev.rolling(n_hi, min_periods=n_hi).max()
    roll_min_low = low_prev.rolling(n_hi, min_periods=n_hi).min()

    top3_mean = close_prev.rolling(n_hi, min_periods=n_hi).apply(
        lambda x: np.sort(x)[-3:].mean() if len(x) >= 3 else np.nan, raw=True
    )

    comp = (roll_max_high - roll_min_low) / (atr20 * math.sqrt(n_hi))

    level = top3_mean
    breakout_threshold = level + m * atr20
    stop_level = level - 0.5 * atr20

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["level"] = level
    out["comp"] = comp
    out["breakout_threshold"] = breakout_threshold
    out["stop_level"] = stop_level
    return out


def generate_signals(df, n_hi, m, c_lo, c_hi, h):
    ind = indicators(df, n_hi, m, c_lo, c_hi, h)

    bar_in_session, is_last_of_session, is_first_of_session = _session_info(df)

    close = df["close"]

    cond_breakout = close > ind["breakout_threshold"]
    cond_comp = (ind["comp"] >= c_lo) & (ind["comp"] <= c_hi)
    cond_not_first_bar = ~is_first_of_session
    cond_enough_bars_in_session = bar_in_session >= 2

    raw_entry = (
        cond_breakout
        & cond_comp
        & cond_not_first_bar
        & cond_enough_bars_in_session
    )
    raw_entry = raw_entry.fillna(False)

    stop_level = ind["stop_level"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    raw_entry_vals = raw_entry.values
    stop_vals = stop_level.values
    is_last_vals = is_last_of_session.values

    in_position = False
    entry_idx = -1
    entry_stop = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False

            if bars_held >= h:
                exit_now = True

            if not exit_now and not np.isnan(close_vals[i]) and not np.isnan(entry_stop):
                if close_vals[i] < entry_stop:
                    exit_now = True

            if not exit_now and is_last_vals[i]:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_stop = np.nan
                continue

        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_stop = stop_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s