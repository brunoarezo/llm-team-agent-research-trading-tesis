import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (13, 15, "int"),
    "drop_cap": (0.5, 3.0, "float"),
    "session_start_hour": (8, 10, "int"),
    "session_end_hour": (15, 17, "int"),
}


def _session_id(df):
    return df.index.normalize()


def _session_open_price(df, session_start_hour):
    is_open_bar = df.index.hour == session_start_hour
    open_price = pd.Series(np.where(is_open_bar, df["open"], np.nan), index=df.index)
    sess = _session_id(df)
    return open_price.groupby(sess).ffill()


def indicators(df, entry_hour, drop_cap, session_start_hour, session_end_hour):
    sess = _session_id(df)

    in_regular_session = (df.index.hour >= session_start_hour) & (df.index.hour < session_end_hour)

    sess_open = _session_open_price(df, session_start_hour)

    running_high = df["high"].where(in_regular_session, np.nan).groupby(sess).cummax()
    running_low = df["low"].where(in_regular_session, np.nan).groupby(sess).cummin()

    session_midpoint = (running_high + running_low) / 2.0

    session_return_pct = (df["close"] - sess_open) / sess_open * 100.0

    below_midpoint = df["close"] < session_midpoint

    is_entry_bar = (df.index.hour == entry_hour) & in_regular_session
    is_last_bar = df.index.hour == (session_end_hour - 1)

    out = pd.DataFrame(index=df.index)
    out["session_open"] = sess_open
    out["session_high_running"] = running_high
    out["session_low_running"] = running_low
    out["session_midpoint"] = session_midpoint
    out["session_return_pct"] = session_return_pct
    out["below_midpoint"] = below_midpoint.astype(float)
    out["is_entry_bar"] = is_entry_bar.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    out["in_regular_session"] = in_regular_session.astype(float)
    return out


def generate_signals(df, entry_hour, drop_cap, session_start_hour, session_end_hour):
    ind = indicators(df, entry_hour, drop_cap, session_start_hour, session_end_hour)

    is_entry_bar = ind["is_entry_bar"] > 0
    below_midpoint = ind["below_midpoint"] > 0
    session_return_pct = ind["session_return_pct"]

    mild_drop = (session_return_pct < 0) & (session_return_pct > -drop_cap)

    entries = is_entry_bar & below_midpoint & mild_drop
    entries = entries.fillna(False)

    exits = ind["is_last_bar"] > 0
    exits = exits.fillna(False)

    return entries, exits