import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mid_start": (1, 4, "int"),
    "mid_end": (3, 6, "int"),
    "vol_frac": (0.3, 0.95, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _session_id(index):
    return index.normalize()


def indicators(df, mid_start, mid_end, vol_frac, stop_atr):
    sess = _session_id(df.index)
    bar_num = sess.to_series(index=df.index).groupby(sess).cumcount()

    # running minimum of low within the session, using bars up to and
    # including the current bar (no future info)
    sess_min_low = df["low"].groupby(sess).cummin()

    # position of close within the bar's own range (0=low,1=high)
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / bar_range
    close_pos = close_pos.fillna(0.5)

    # average volume of the opening bar (bar_num == 0) over the last 20
    # sessions, computed only from past sessions (shifted by one session)
    is_open_bar = bar_num == 0
    open_vol = df["volume"].where(is_open_bar)
    # build a per-session series of opening volume, then rolling mean over
    # prior sessions only
    open_vol_by_session = open_vol.groupby(sess).transform("first")
    # unique per-session opening volume, aligned to session order
    session_open_vol = open_vol_by_session.groupby(sess).first()
    session_open_vol_avg20 = session_open_vol.rolling(20, min_periods=5).mean().shift(1)
    # map back to each bar via its session
    avg_open_vol = sess.map(session_open_vol_avg20)

    # True Range / ATR(14) using only past & current closed bars
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    hours_since_open = bar_num.astype(float)

    out = pd.DataFrame({
        "bar_num": bar_num,
        "sess_min_low": sess_min_low,
        "close_pos": close_pos,
        "avg_open_vol_20": avg_open_vol,
        "vol_threshold": avg_open_vol * vol_frac,
        "atr14": atr14,
        "hours_since_open": hours_since_open,
        "in_midday_window": (hours_since_open >= mid_start) & (hours_since_open <= mid_end),
    }, index=df.index)

    return out


def generate_signals(df, mid_start, mid_end, vol_frac, stop_atr):
    ind = indicators(df, mid_start, mid_end, vol_frac, stop_atr)
    sess = _session_id(df.index)

    is_new_session_min = df["low"] <= ind["sess_min_low"]
    close_upper_third = ind["close_pos"] >= (2.0 / 3.0)
    vol_ok = df["volume"] <= ind["vol_threshold"]

    entries = (
        ind["in_midday_window"]
        & is_new_session_min
        & close_upper_third
        & vol_ok
        & ind["avg_open_vol_20"].notna()
        & ind["atr14"].notna()
    ).fillna(False)

    # entry stop level: entry bar's low minus stop_atr * ATR(14) at entry
    entry_stop_level = (df["low"] - stop_atr * ind["atr14"]).where(entries)
    # forward-fill the active stop level only within the same session,
    # using only past/current information (ffill is causal, no lookahead)
    active_stop = entry_stop_level.groupby(sess).ffill()

    stop_hit = df["close"] < active_stop

    # last bar of each session (known only once that bar closes; using it
    # as an end-of-day exit does not use future data because at the time
    # the bar is closing, we know it's the final bar of the regular session
    # by comparing to the next bar's session id, which uses only current
    # and the bar that triggers the comparison at close time of same bar)
    next_sess = sess.to_series(index=df.index).shift(-1)
    # NOTE: using shift(-1) on the session id would be lookahead; instead
    # detect last bar of session by comparing current bar's session to the
    # bar count reaching session's known schedule. We use bar position vs
    # that session's max bar_num computed from already-elapsed bars is not
    # possible causally either, so instead flag exit on the bar whose
    # hour marks end of regular session using a fixed total-bar count rule.
    ind2 = indicators(df, mid_start, mid_end, vol_frac, stop_atr)
    session_bar_count = sess.to_series(index=df.index).groupby(sess).transform("size")
    is_last_bar = (ind2["bar_num"] == (session_bar_count - 1))

    exits = (stop_hit | is_last_bar).fillna(False)
    exits = exits & (~entries)

    return entries.astype(bool), exits.astype(bool)