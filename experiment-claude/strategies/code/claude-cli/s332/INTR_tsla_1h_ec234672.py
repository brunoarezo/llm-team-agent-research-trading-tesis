import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_gap": (0.2, 2.0, "float"),
    "n_ref": (2, 6, "int"),
    "k_stop": (0.5, 3.0, "float"),
    "bars_per_session": (5, 9, "int"),
}


def _session_id(df):
    return df.index.normalize()


def _session_groups(df, bars_per_session):
    sess = _session_id(df)
    pos = sess.to_series().groupby(sess).cumcount()
    pos.index = df.index
    return sess, pos


def indicators(df, n_atr, k_gap, n_ref, k_stop, bars_per_session):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sess, pos = _session_groups(df, bars_per_session)
    sess_series = pd.Series(sess, index=df.index)

    # Daily close (using last known bar of each session, computed with closed data only)
    daily_close = close.groupby(sess_series).last()
    daily_high = high.groupby(sess_series).max()
    daily_low = low.groupby(sess_series).min()
    # Daily ATR proxy on daily closes (true range using daily high/low/prev close),
    # shifted by 1 so today's ATR uses only prior days' data.
    prev_daily_close = daily_close.shift(1)
    tr = pd.concat(
        [
            (daily_high - daily_low),
            (daily_high - prev_daily_close).abs(),
            (daily_low - prev_daily_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    daily_atr = tr.rolling(n_atr, min_periods=n_atr).mean().shift(1)

    # First bar (open) of each session
    session_open = open_.groupby(sess_series).transform("first")
    # Previous session's last close, known once prev session finished
    prev_session_close = daily_close.shift(1)
    prev_session_close_bar = sess_series.map(prev_session_close)

    daily_atr_bar = sess_series.map(daily_atr)

    gap = session_open - prev_session_close_bar
    gap_down = gap <= -k_gap * daily_atr_bar

    # Cumulative return from session open up to current bar (only valid, computed causally)
    cum_ret = (close - session_open) / session_open

    # Reference bar close (bar index n_ref within session), forward-filled within session
    is_ref_bar = pos == n_ref
    ref_close = close.where(is_ref_bar)
    ref_close_ff = ref_close.groupby(sess_series).ffill()
    ref_cum_ret = ((ref_close_ff - session_open) / session_open)

    # Session running low up to and including current bar (causal)
    session_low_running = low.groupby(sess_series).cummin()

    # Intraday ATR proxy: rolling true range mean over n_atr bars (causal, using bar data)
    prev_close = close.shift(1)
    intraday_tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    intraday_atr = intraday_tr.rolling(n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["session_pos"] = pos
    out["daily_atr"] = daily_atr_bar
    out["gap"] = gap
    out["gap_down"] = gap_down.astype(float)
    out["cum_ret"] = cum_ret
    out["ref_cum_ret"] = ref_cum_ret
    out["session_low_running"] = session_low_running
    out["intraday_atr"] = intraday_atr
    out["bars_per_session"] = bars_per_session
    return out


def generate_signals(df, n_atr, k_gap, n_ref, k_stop, bars_per_session):
    ind = indicators(df, n_atr, k_gap, n_ref, k_stop, bars_per_session)
    sess, pos = _session_groups(df, bars_per_session)
    sess_series = pd.Series(sess, index=df.index)

    is_ref_bar = pos == n_ref
    condition = (ind["gap_down"] == 1.0) & (ind["ref_cum_ret"] < 0)
    entries = (is_ref_bar & condition).fillna(False)

    # Entry price and reference low, forward-filled from the entry bar within the session
    entry_low = df["low"].where(entries)
    entry_low_ff = entry_low.groupby(sess_series).ffill()
    entry_atr = ind["intraday_atr"].where(entries)
    entry_atr_ff = entry_atr.groupby(sess_series).ffill()

    stop_level = entry_low_ff - k_stop * entry_atr_ff
    stop_hit = (df["close"] < stop_level) & entry_low_ff.notna()

    last_bar = pos == (bars_per_session - 1)

    # Only active after an entry has occurred within the session (position open state)
    entered_flag = entries.groupby(sess_series).cumsum() > 0
    exits = ((stop_hit | last_bar) & entered_flag).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits