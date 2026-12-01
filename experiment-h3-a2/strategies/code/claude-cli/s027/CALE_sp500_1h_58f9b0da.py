import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (1.0, 3.5, "float"),
    "n": (10, 40, "int"),
    "s": (1.0, 4.0, "float"),
    "atr_period": (7, 21, "int"),
    "session_hour": (20, 22, "int"),
}


def _session_flags(df, session_hour):
    hours = df.index.hour
    is_close_bar = hours == session_hour
    is_open_bar = hours == (session_hour + 7) % 24
    return is_close_bar, is_open_bar


def indicators(df, k, n, s, atr_period, session_hour):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    is_close_bar, is_open_bar = _session_flags(df, session_hour)

    day = df.index.normalize()
    day_open = close.groupby(day).transform("first")
    session_return = (close - day_open) / day_open

    session_return_on_close = session_return.where(is_close_bar)
    session_return_ffill = session_return_on_close.ffill()
    prev_session_return = session_return_ffill.shift(1)

    rolling_std = prev_session_return.rolling(window=n, min_periods=n).std()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_return
    out["session_return_at_close"] = session_return_on_close
    out["rolling_std_prev_sessions"] = rolling_std
    out["atr"] = atr
    out["is_close_bar"] = is_close_bar.astype(float)
    out["is_open_bar"] = is_open_bar.astype(float)
    out["entry_threshold"] = -k * rolling_std
    return out


def generate_signals(df, k, n, s, atr_period, session_hour):
    ind = indicators(df, k, n, s, atr_period, session_hour)

    close = df["close"]
    is_close_bar = ind["is_close_bar"] > 0.5
    is_open_bar = ind["is_open_bar"] > 0.5

    session_ret = ind["session_return"]
    threshold = ind["entry_threshold"]

    valid_filter = ind["rolling_std_prev_sessions"].notna()
    not_extreme_drop = session_ret > threshold

    entries = is_close_bar & valid_filter & not_extreme_drop

    exits_scheduled = is_open_bar.copy()
    exits_scheduled[~is_open_bar] = False

    atr = ind["atr"]
    n_bars = len(df)
    entries_arr = entries.to_numpy()
    is_open_arr = is_open_bar.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    exits_arr = np.zeros(n_bars, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n_bars):
        if in_position:
            stop_level = entry_price - s * entry_atr
            if not np.isnan(stop_level) and close_arr[i] < stop_level:
                exits_arr[i] = True
                in_position = False
            elif is_open_arr[i]:
                exits_arr[i] = True
                in_position = False

        if not in_position and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits