import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_len": (10, 30, "int"),
    "gap_atr_min": (0.05, 0.6, "float"),
    "or_bars": (1, 3, "int"),
    "stop_atr": (1.0, 3.0, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, atr_len, gap_atr_min, or_bars, stop_atr):
    idx = df.index
    sess = _session_id(idx)
    sess_change = sess.ne(sess.shift(1))
    sess_change.iloc[0] = True

    bar_in_session = sess_change.astype(int).groupby(sess).transform(
        lambda s: np.arange(1, len(s) + 1)
    )
    # bar_in_session computed differently: need per-bar position within its session
    bar_num = pd.Series(np.arange(len(df)), index=idx)
    first_bar_pos = bar_num.groupby(sess).transform("min")
    pos_in_session = bar_num - first_bar_pos  # 0-indexed position within session

    session_open = df["open"].groupby(sess).transform("first")

    # Session high/low built progressively using only bars up to current (closed) bar
    running_high = df["high"].groupby(sess).cummax()
    running_low = df["low"].groupby(sess).cummin()

    # Opening range high: max of high over the first or_bars bars of the session (using closed bars only)
    or_mask = pos_in_session < or_bars
    or_high_vals = df["high"].where(or_mask)
    or_high = or_high_vals.groupby(sess).transform(
        lambda s: s.ffill().iloc[-1] if s.notna().any() else np.nan
    )
    # Proper progressive OR high: cumulative max restricted to the OR window, held constant after
    or_high_running = or_high_vals.groupby(sess).cummax()
    or_high_final = or_high_running.groupby(sess).transform(
        lambda s: s.ffill()
    )

    # Previous session close and previous session's completed high/low (for gap and ATR)
    sess_last_close = df["close"].groupby(sess).transform("last")
    sess_high_final = df["high"].groupby(sess).transform("max")
    sess_low_final = df["low"].groupby(sess).transform("max") * 0 + df["low"].groupby(sess).transform("min")

    # Build one-row-per-session series of completed sessions (open, close, high, low) shifted by 1 session
    sess_keys = sess.drop_duplicates()
    per_sess_close = sess_last_close.groupby(sess).first()
    per_sess_open = session_open.groupby(sess).first()
    per_sess_high = sess_high_final.groupby(sess).first()
    per_sess_low = sess_low_final.groupby(sess).first()
    per_sess_range = per_sess_high - per_sess_low

    prev_close = per_sess_close.shift(1)
    prev_range_atr = per_sess_range.shift(1).rolling(atr_len, min_periods=atr_len).mean()

    gap = per_sess_open - prev_close
    gap_full = gap.reindex(sess).values
    gap_series = pd.Series(gap_full, index=idx)

    atr_full = prev_range_atr.reindex(sess).values
    atr_session = pd.Series(atr_full, index=idx)

    gap_threshold = gap_atr_min * atr_session

    or_high_series = or_high_final

    out = pd.DataFrame(index=idx)
    out["gap"] = gap_series
    out["atr_session"] = atr_session
    out["gap_threshold"] = gap_threshold
    out["or_high"] = or_high_series
    out["pos_in_session"] = pos_in_session
    out["session_open"] = session_open
    out["running_high"] = running_high
    out["running_low"] = running_low
    out["is_last_bar"] = sess.ne(sess.shift(-1)).fillna(True) if False else None
    return out.drop(columns=["is_last_bar"])


def generate_signals(df, atr_len, gap_atr_min, or_bars, stop_atr):
    idx = df.index
    sess = _session_id(idx)
    ind = indicators(df, atr_len, gap_atr_min, or_bars, stop_atr)

    pos_in_session = ind["pos_in_session"]
    or_high = ind["or_high"]
    gap = ind["gap"]
    gap_threshold = ind["gap_threshold"]

    valid_gap_session = (gap > gap_threshold) & gap_threshold.notna()

    # Confirmation: first bar AFTER the opening range whose close exceeds or_high
    after_or = pos_in_session >= or_bars
    breakout = after_or & (df["close"] > or_high) & valid_gap_session & or_high.notna()

    # only first breakout bar per session
    breakout_cum = breakout.groupby(sess).cumsum()
    first_breakout = breakout & (breakout_cum == 1)

    entries = first_breakout.fillna(False)

    # Exit: last bar of session (always) OR stop hit while in position.
    is_last_bar_of_session = sess.ne(sess.shift(-1))
    is_last_bar_of_session.iloc[-1] = True

    entry_price = df["close"].where(entries).groupby(sess).ffill()
    atr_session = ind["atr_session"].groupby(sess).ffill()
    stop_level = entry_price - stop_atr * atr_session

    in_trade_window = entries.groupby(sess).cumsum() > 0
    stop_hit = in_trade_window & (df["close"] < stop_level) & entry_price.notna()

    exits = (is_last_bar_of_session | stop_hit) & in_trade_window
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits