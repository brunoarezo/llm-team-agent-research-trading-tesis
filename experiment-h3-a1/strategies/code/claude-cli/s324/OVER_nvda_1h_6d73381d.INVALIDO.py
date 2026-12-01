import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "k": (0.2, 2.5, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, n, k, hold_max):
    idx = df.index
    date = pd.Series(idx.date, index=idx)

    is_last_of_day = date != date.shift(-1)
    is_first_of_day = date != date.shift(1)

    first_open = df["open"].where(is_first_of_day).groupby(date).transform("first")
    prev_close = df["close"].shift(1)

    intraday_ret_running = (prev_close / first_open) - 1.0
    intraday_ret_closed_session = intraday_ret_running.where(is_last_of_day)

    daily_ret_series = intraday_ret_closed_session.ffill()
    session_ret_std = daily_ret_series.rolling(n, min_periods=n).std()
    session_ret_std_lagged = session_ret_std.shift(1)

    threshold = -k * session_ret_std_lagged

    bars_since_entry_ok = is_first_of_day.astype(int)

    out = pd.DataFrame(index=idx)
    out["is_last_of_day"] = is_last_of_day.astype(float)
    out["is_first_of_day"] = is_first_of_day.astype(float)
    out["intraday_ret_closed_session"] = intraday_ret_closed_session
    out["session_ret_std_lagged"] = session_ret_std_lagged
    out["threshold"] = threshold
    out["cond_negative_session"] = (intraday_ret_running < threshold).astype(float)
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, n, k, hold_max):
    idx = df.index
    date = pd.Series(idx.date, index=idx)

    is_last_of_day = date != date.shift(-1)
    is_first_of_day = date != date.shift(1)

    first_open = df["open"].where(is_first_of_day).groupby(date).transform("first")
    prev_close = df["close"].shift(1)

    intraday_ret_running = (prev_close / first_open) - 1.0
    intraday_ret_closed_session = intraday_ret_running.where(is_last_of_day)

    daily_ret_series = intraday_ret_closed_session.ffill()
    session_ret_std = daily_ret_series.rolling(n, min_periods=n).std()
    session_ret_std_lagged = session_ret_std.shift(1)

    threshold = -k * session_ret_std_lagged

    entries = is_last_of_day & (intraday_ret_running < threshold) & threshold.notna()
    entries = entries.fillna(False)

    exits = pd.Series(False, index=idx)

    n_bars = len(idx)
    pos_open = False
    bars_held = 0
    entry_i = -1
    exit_arr = np.zeros(n_bars, dtype=bool)
    entries_arr = entries.to_numpy()
    is_first_arr = is_first_of_day.to_numpy()

    for i in range(n_bars):
        if pos_open:
            bars_held += 1
            forced = bars_held >= int(hold_max)
            natural = is_first_arr[i] and i > entry_i
            if natural or forced:
                exit_arr[i] = True
                pos_open = False
        if not pos_open and entries_arr[i]:
            pos_open = True
            bars_held = 0
            entry_i = i

    exits = pd.Series(exit_arr, index=idx)

    return entries, exits