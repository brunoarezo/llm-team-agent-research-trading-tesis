import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_tokio": (0, 3, "int"),
    "n_ma": (10, 60, "int"),
    "hold_bars": (4, 16, "int"),
    "n_stop": (5, 30, "int"),
}


def indicators(df, hora_tokio, n_ma, hold_bars, n_stop):
    close = df["close"]

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    stop_level = df["low"].shift(1).rolling(window=n_stop, min_periods=n_stop).min()

    dow = df.index.dayofweek
    hour = df.index.hour

    is_tue_wed = pd.Series(np.isin(dow, [1, 2]), index=df.index)
    is_session_open_hour = pd.Series(hour == hora_tokio, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["stop_level"] = stop_level
    out["is_tue_wed"] = is_tue_wed
    out["is_session_open_hour"] = is_session_open_hour
    out["above_ma"] = close > ma
    return out


def generate_signals(df, hora_tokio, n_ma, hold_bars, n_stop):
    close = df["close"]
    ind = indicators(df, hora_tokio, n_ma, hold_bars, n_stop)

    session_start = ind["is_tue_wed"] & ind["is_session_open_hour"]
    above_ma = ind["above_ma"].fillna(False)

    entries = (session_start & above_ma).fillna(False)

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    stop_arr = ind["stop_level"].to_numpy()
    close_arr = close.to_numpy()
    entry_idx = np.flatnonzero(entries.to_numpy())

    for idx in entry_idx:
        time_exit_idx = idx + hold_bars
        stop_val = stop_arr[idx]

        end = min(time_exit_idx, n - 1)
        stop_hit_idx = None
        if not np.isnan(stop_val):
            for j in range(idx + 1, end + 1):
                if close_arr[j] < stop_val:
                    stop_hit_idx = j
                    break

        if stop_hit_idx is not None:
            exit_arr[stop_hit_idx] = True
        elif time_exit_idx < n:
            exit_arr[time_exit_idx] = True
        else:
            exit_arr[n - 1] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits