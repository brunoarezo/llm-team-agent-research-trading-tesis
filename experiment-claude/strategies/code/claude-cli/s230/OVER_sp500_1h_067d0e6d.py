import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_dias": (5, 40, "int"),
    "close_hour": (0, 23, "int"),
    "open_hour": (0, 23, "int"),
    "hold_bars": (2, 30, "int"),
    "pos_min": (0.2, 0.8, "float"),
}


def _session_parts(df, close_hour, open_hour):
    hours = df.index.hour
    is_open = pd.Series(hours == open_hour, index=df.index)
    is_close = pd.Series(hours == close_hour, index=df.index)

    # id de sesion: se incrementa en cada barra de apertura declarada
    session_id = is_open.cumsum()
    valid_session = session_id > 0  # descarta la sesion incompleta inicial

    sess_high = df["high"].groupby(session_id).cummax()
    sess_low = df["low"].groupby(session_id).cummin()
    sess_range = sess_high - sess_low

    return is_open, is_close, sess_low, sess_range, valid_session


def indicators(df, n_dias, close_hour, open_hour, hold_bars, pos_min):
    is_open, is_close, sess_low, sess_range, valid_session = _session_parts(
        df, close_hour, open_hour
    )

    range_at_close = sess_range.where(is_close & valid_session)
    closed_only = range_at_close.dropna()
    median_prev = closed_only.rolling(window=n_dias, min_periods=n_dias).median().shift(1)
    median_hist = median_prev.reindex(df.index).ffill()

    denom = sess_range.replace(0.0, np.nan)
    position_in_range = ((df["close"] - sess_low) / denom).fillna(0.0)

    out = pd.DataFrame(index=df.index)
    out["session_range"] = sess_range
    out["median_range_hist"] = median_hist
    out["position_in_range"] = position_in_range
    out["is_close_bar"] = is_close.astype(float)
    out["is_open_bar"] = is_open.astype(float)
    return out


def generate_signals(df, n_dias, close_hour, open_hour, hold_bars, pos_min):
    is_open, is_close, sess_low, sess_range, valid_session = _session_parts(
        df, close_hour, open_hour
    )

    range_at_close = sess_range.where(is_close & valid_session)
    closed_only = range_at_close.dropna()
    median_prev = closed_only.rolling(window=n_dias, min_periods=n_dias).median().shift(1)
    median_hist_at_close = median_prev.reindex(df.index)

    denom = sess_range.replace(0.0, np.nan)
    position_in_range = ((df["close"] - sess_low) / denom).fillna(0.0)

    contracted_range = (sess_range < median_hist_at_close) & median_hist_at_close.notna()
    upper_half = position_in_range > pos_min

    entries = (is_close & valid_session & contracted_range & upper_half).fillna(False)

    n = len(df)
    is_open_arr = is_open.to_numpy()
    exits_arr = is_open_arr.copy()
    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        end = min(pos + int(hold_bars), n - 1)
        if pos + 1 <= end:
            found = is_open_arr[pos + 1: end + 1].any()
        else:
            found = False
        if not found:
            exits_arr[end] = True

    exits = pd.Series(exits_arr, index=df.index).astype(bool)
    entries = entries.astype(bool)

    return entries, exits