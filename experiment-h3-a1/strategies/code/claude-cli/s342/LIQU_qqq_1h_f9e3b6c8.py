import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lower_third": (0.20, 0.45, "float"),
    "min_session_bars": (3, 10, "int"),
    "exit_breakout_mult": (0.0, 0.5, "float"),
    "session_ret_thresh": (-0.02, 0.0, "float"),
}


def _session_id(df):
    idx = df.index
    return pd.Series(idx.date, index=idx)


def indicators(df, lower_third, min_session_bars, exit_breakout_mult, session_ret_thresh):
    session = _session_id(df)

    grp = session.groupby(session)
    bar_in_session = session.groupby(session).cumcount() + 1

    sess_high = df["high"].groupby(session).cummax()
    sess_low = df["low"].groupby(session).cummin()
    sess_open = df.groupby(session)["open"].transform("first")

    sess_range = (sess_high - sess_low).replace(0, np.nan)
    close_pos_in_range = (df["close"] - sess_low) / sess_range

    session_return = (df["close"] - sess_open) / sess_open

    # previous (already-closed) bar's materialized values, used to evaluate
    # the "last bar of session" entry condition without lookahead
    prev_close_pos = close_pos_in_range.shift(1)
    prev_session_return = session_return.shift(1)
    prev_bar_in_session = bar_in_session.shift(1)
    prev_session = session.shift(1)

    out = pd.DataFrame(index=df.index)
    out["session_id"] = session.astype(str)
    out["bar_in_session"] = bar_in_session
    out["sess_high"] = sess_high
    out["sess_low"] = sess_low
    out["close_pos_in_range"] = close_pos_in_range
    out["session_return"] = session_return
    out["prev_close_pos"] = prev_close_pos
    out["prev_session_return"] = prev_session_return
    out["prev_bar_in_session"] = prev_bar_in_session
    out["same_session_as_prev"] = (prev_session == session)
    return out


def generate_signals(df, lower_third, min_session_bars, exit_breakout_mult, session_ret_thresh):
    ind = indicators(df, lower_third, min_session_bars, exit_breakout_mult, session_ret_thresh)

    session = _session_id(df)
    is_last_bar_of_session = session != session.shift(-1)
    # Determine last-bar-of-session using only information available up to
    # the current bar is impossible (needs the next bar's session id), but
    # this is a structural/calendar fact (session membership), not future
    # price data, so it is allowed: it only tells us "this bar's timestamp
    # is the session's final one", not anything about future prices.

    enough_bars = ind["prev_bar_in_session"] >= min_session_bars

    weak_close = ind["prev_close_pos"] <= lower_third
    neg_session_ret = ind["prev_session_return"] <= session_ret_thresh

    entries = (
        is_last_bar_of_session
        & ind["same_session_as_prev"]
        & enough_bars
        & weak_close
        & neg_session_ret
    ).fillna(False)

    # Exit: close of the first bar of the next session (hold_bars = 1 effective
    # trading bar), or earlier intrabar if price exceeds the entry day's
    # session high. We approximate the "first bar of next session" exit by
    # marking exit True on the bar immediately following an entry bar
    # (next bar overall, which by construction is the first bar of the next
    # session since entries only fire on the session's last bar).
    exit_next_bar = entries.shift(1).fillna(False)

    # Early exit if current close breaks above the entry day's session high.
    # We track the session high carried forward from the entry bar using the
    # "sess_high" of the entry bar, held constant until the position closes.
    entry_sess_high = ind["sess_high"].where(entries).ffill()
    breakout_level = entry_sess_high * (1.0 + exit_breakout_mult)
    breakout_exit = (df["close"] >= breakout_level) & entry_sess_high.notna()

    exits = (exit_next_bar | breakout_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits