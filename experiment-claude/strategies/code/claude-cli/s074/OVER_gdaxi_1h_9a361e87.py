import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (-0.005, 0.005, "float"),
    "hold_max": (10, 30, "int"),
    "session_start_hour": (7, 10, "int"),
    "session_end_hour": (15, 18, "int"),
}


def _session_flags(df, session_start_hour, session_end_hour):
    hours = df.index.hour
    is_open_bar = hours == session_start_hour
    is_close_bar = hours == session_end_hour
    return is_open_bar, is_close_bar


def indicators(df, umbral_ret, hold_max, session_start_hour, session_end_hour):
    close = df["close"]
    is_open_bar, is_close_bar = _session_flags(df, session_start_hour, session_end_hour)

    n = len(df)
    open_close_val = np.full(n, np.nan)
    session_ret = np.full(n, np.nan)

    last_open_close = np.nan
    close_vals = close.to_numpy()

    for i in range(n):
        if is_open_bar[i]:
            last_open_close = close_vals[i]
        open_close_val[i] = last_open_close
        if is_close_bar[i] and not np.isnan(last_open_close):
            session_ret[i] = (close_vals[i] / last_open_close) - 1.0

    out = pd.DataFrame(index=df.index)
    out["open_close_ref"] = open_close_val
    out["session_ret"] = session_ret
    out["is_open_bar"] = is_open_bar
    out["is_close_bar"] = is_close_bar
    out["umbral_ret"] = umbral_ret
    return out


def generate_signals(df, umbral_ret, hold_max, session_start_hour, session_end_hour):
    ind = indicators(df, umbral_ret, hold_max, session_start_hour, session_end_hour)

    is_open_bar = ind["is_open_bar"].to_numpy()
    is_close_bar = ind["is_close_bar"].to_numpy()
    session_ret = ind["session_ret"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1

        if in_position and (is_open_bar[i] or bars_held >= hold_max):
            exits[i] = True
            in_position = False
            bars_held = 0

        if (not in_position) and is_close_bar[i] and not np.isnan(session_ret[i]):
            if session_ret[i] < umbral_ret:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits