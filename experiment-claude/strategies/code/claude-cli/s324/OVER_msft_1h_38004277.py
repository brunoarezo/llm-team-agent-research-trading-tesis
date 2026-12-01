import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pos_min": (0.55, 0.90, "float"),
    "ret_min": (-0.01, 0.01, "float"),
    "hold_bars": (1, 2, "int"),
    "bars_per_session": (5, 9, "int"),
}


def _session_first_open(df, bars_per_session):
    n = len(df)
    idx = np.arange(n)
    session_id = idx // bars_per_session
    first_open = df["open"].groupby(session_id).transform("first")
    return first_open, session_id


def _is_last_bar_of_session(n, bars_per_session):
    idx = np.arange(n)
    session_id = idx // bars_per_session
    pos_in_session = idx - session_id * bars_per_session
    # última barra completa de cada sesión de tamaño bars_per_session
    is_last = pos_in_session == (bars_per_session - 1)
    return is_last


def indicators(df, close_pos_min, ret_min, hold_bars, bars_per_session):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range
    close_pos = close_pos.fillna(0.5)

    first_open, session_id = _session_first_open(df, bars_per_session)
    session_ret = (close - first_open) / first_open

    n = len(df)
    is_last_bar = pd.Series(_is_last_bar_of_session(n, bars_per_session), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["close_pos"] = close_pos
    out["session_ret"] = session_ret
    out["is_last_bar"] = is_last_bar.astype(float)
    return out


def generate_signals(df, close_pos_min, ret_min, hold_bars, bars_per_session):
    ind = indicators(df, close_pos_min, ret_min, hold_bars, bars_per_session)

    strong_close = ind["close_pos"] >= close_pos_min
    ret_ok = ind["session_ret"] >= ret_min
    is_last_bar = ind["is_last_bar"] > 0.5

    entries = strong_close & ret_ok & is_last_bar
    entries = entries.fillna(False)

    exits = entries.shift(hold_bars).fillna(False)
    exits = exits.astype(bool)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits