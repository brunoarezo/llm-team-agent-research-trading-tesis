import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_mult": (0.2, 1.5, "float"),
    "atr_len": (5, 50, "int"),
    "recover_pct": (0.3, 0.9, "float"),
    "hold_bars": (1, 8, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, gap_mult, atr_len, recover_pct, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    sess = _session_id(df.index)
    is_first_bar = sess.ne(sess.shift(1))

    prev_close_bar = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close_bar).abs(),
            (low - prev_close_bar).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    # ATR as of end of previous session (last value before current session started)
    atr_prev_session = atr.shift(1).where(is_first_bar).groupby(sess).transform("first")
    atr_prev_session = atr_prev_session.ffill()

    # close of previous session's last bar
    prev_session_close = close.shift(1).where(is_first_bar).groupby(sess).transform("first")
    prev_session_close = prev_session_close.ffill()

    gap = prev_session_close - open_
    gap_threshold = gap_mult * atr_prev_session

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    recovered = close > open_

    first_bar_count = sess.groupby(sess).cumcount() + 1

    ind = pd.DataFrame(index=df.index)
    ind["is_first_bar"] = is_first_bar
    ind["gap"] = gap
    ind["gap_threshold"] = gap_threshold
    ind["atr_prev_session"] = atr_prev_session
    ind["prev_session_close"] = prev_session_close
    ind["recovered"] = recovered
    ind["close_pos_in_range"] = close_pos_in_range
    ind["bar_in_session"] = first_bar_count
    ind["hold_bars_param"] = hold_bars

    return ind


def generate_signals(df, gap_mult, atr_len, recover_pct, hold_bars):
    ind = indicators(df, gap_mult, atr_len, recover_pct, hold_bars)
    sess = _session_id(df.index)

    is_first_bar = ind["is_first_bar"]
    gap_down = ind["gap"] > ind["gap_threshold"]
    recovered = ind["recovered"]
    close_pos_ok = ind["close_pos_in_range"] > recover_pct

    entry_condition = is_first_bar & gap_down & recovered & close_pos_ok
    entries = entry_condition.fillna(False)

    bar_in_session = ind["bar_in_session"]
    last_bar_of_session = sess.ne(sess.shift(-1))

    exits = pd.Series(False, index=df.index)

    entry_sessions = sess[entries]
    for session_val in entry_sessions.unique():
        session_mask = sess == session_val
        session_bars = bar_in_session[session_mask]
        entry_bar_num = session_bars[entries[session_mask]].iloc[0]
        exit_bar_num = entry_bar_num + hold_bars

        session_idx = df.index[session_mask]
        session_last_bar = last_bar_of_session[session_mask]

        exit_target = (session_bars >= exit_bar_num) | session_last_bar
        exit_candidates = session_idx[exit_target.values]
        if len(exit_candidates) > 0:
            exits.loc[exit_candidates[0]] = True

    return entries, exits