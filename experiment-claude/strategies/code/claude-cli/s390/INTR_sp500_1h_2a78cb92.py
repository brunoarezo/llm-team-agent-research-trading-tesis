import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (10, 13, "int"),
    "morning_drop": (0.1, 1.5, "float"),
    "ma_win": (10, 60, "int"),
    "hold_max": (2, 8, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _session_first_bar_mask(sess):
    return sess != sess.shift(1)


def indicators(df, entry_hour, morning_drop, ma_win, hold_max):
    close = df["close"]
    sess = _session_id(df.index)

    is_first_bar = _session_first_bar_mask(sess)
    session_open = close.where(is_first_bar).groupby(sess).ffill()

    morning_ret = close / session_open - 1.0

    hour = pd.Series(df.index.hour, index=df.index)
    entry_bar_mask = hour == entry_hour

    morning_ret_at_entry = morning_ret.shift(1).where(entry_bar_mask)
    morning_ret_at_entry = morning_ret_at_entry.groupby(sess).ffill()
    morning_ret_at_entry = morning_ret_at_entry.where(entry_bar_mask)

    prev_session_close = close.where(is_first_bar.shift(1).fillna(False).astype(bool) == False, np.nan)
    daily_close = close.groupby(sess).transform("last")
    prev_daily_close = daily_close.groupby(sess).first().shift(1)
    sess_series = sess
    prev_close_map = prev_daily_close.reindex(sess_series.values)
    prev_close_map.index = df.index

    ma = close.rolling(ma_win, min_periods=ma_win).mean()

    out = pd.DataFrame(index=df.index)
    out["morning_ret"] = morning_ret
    out["morning_ret_at_entry"] = morning_ret_at_entry
    out["prev_session_close"] = prev_close_map
    out["ma"] = ma
    out["hour"] = hour
    return out


def generate_signals(df, entry_hour, morning_drop, ma_win, hold_max):
    close = df["close"]
    sess = _session_id(df.index)
    n = len(df)

    ind = indicators(df, entry_hour, morning_drop, ma_win, hold_max)

    hour = ind["hour"]
    is_entry_hour = hour == entry_hour

    weak_morning = ind["morning_ret_at_entry"] < -(morning_drop / 100.0)
    not_broken = ind["prev_session_close"] > ind["ma"]

    entries = (is_entry_hour & weak_morning & not_broken).fillna(False)

    is_first_bar = _session_first_bar_mask(df.index).astype(bool) if False else _session_first_bar_mask(sess)

    sess_vals = sess.values
    sess_change = np.empty(n, dtype=bool)
    sess_change[0] = True
    sess_change[1:] = sess_vals[1:] != sess_vals[:-1]

    is_last_bar = np.empty(n, dtype=bool)
    is_last_bar[:-1] = sess_vals[1:] != sess_vals[:-1]
    is_last_bar[-1] = True

    entries_arr = entries.values
    exits_arr = np.zeros(n, dtype=bool)

    bars_since_entry = -1
    in_position = False
    for i in range(n):
        if sess_change[i]:
            in_position = False
            bars_since_entry = -1

        if in_position:
            bars_since_entry += 1
            if is_last_bar[i] or bars_since_entry >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = -1

        if entries_arr[i] and not in_position:
            in_position = True
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits