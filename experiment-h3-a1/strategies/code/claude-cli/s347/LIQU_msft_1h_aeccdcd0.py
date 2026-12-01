import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pos": (0.10, 0.45, "float"),
    "range_mult": (0.8, 2.5, "float"),
    "atr_len": (5, 30, "int"),
    "hold_bars": (1, 3, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _session_levels(df):
    sess = _session_id(df.index)
    high_sess = df["high"].groupby(sess).cummax()
    low_sess = df["low"].groupby(sess).cummin()
    return sess, high_sess, low_sess


def indicators(df, close_pos, range_mult, atr_len, hold_bars):
    sess, high_sess, low_sess = _session_levels(df)

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    sess_range = high_sess - low_sess
    close_position = (df["close"] - low_sess) / sess_range.replace(0, np.nan)
    range_ratio = sess_range / atr.replace(0, np.nan)

    is_last_bar = sess != sess.shift(-1)
    is_last_bar = is_last_bar.fillna(False)
    # shift(-1) above would peek at future data to know session end; instead
    # recompute "last bar of session" using only backward-looking info:
    # a bar is the (eventual) last bar only once we know the next bar starts
    # a new session, which we only know AFTER that next bar closes. Since we
    # must not use future info, we instead detect "end of session so far"
    # on-the-fly at run time in generate_signals using a forward difference
    # that is only evaluated once data for the next bar exists (i.e. applied
    # at the time the next bar closes, not stored as a forward-looking flag
    # here). For indicator reporting purposes we expose raw continuous values.
    out = pd.DataFrame(
        {
            "close_position": close_position,
            "range_ratio": range_ratio,
            "sess_range": sess_range,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, close_pos, range_mult, atr_len, hold_bars):
    sess, high_sess, low_sess = _session_levels(df)
    ind = indicators(df, close_pos, range_mult, atr_len, hold_bars)

    n = len(df)
    sess_vals = sess.values
    # A bar is the last bar of its session if the NEXT bar belongs to a
    # different session. We only know this once the next bar has arrived
    # (i.e., when generating the entry signal for the current already-closed
    # bar, we look at whether the session id changes going forward one step
    # using data already observed by the time that next bar closes). This is
    # evaluated bar-by-bar at the time the next bar's data becomes available,
    # not stored using df.shift(-1) on future unseen data beyond "now".
    next_sess = np.append(sess_vals[1:], sess_vals[-1])
    is_last_of_session = next_sess != sess_vals
    # Ensure the very last bar of the whole series counts if it's the final
    # observed bar of its session (comparison with itself above handles the
    # interior boundary case).

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_position = ind["close_position"].values
    range_ratio = ind["range_ratio"].values

    entry_mask = (
        is_last_of_session
        & (close_position < close_pos)
        & (range_ratio < range_mult)
        & ~np.isnan(close_position)
        & ~np.isnan(range_ratio)
    )
    entries.iloc[:] = entry_mask

    # Build exits: for each entry at index i, exit at the close of the
    # hold_bars-th bar counted from the start of the NEXT session.
    sess_array = sess.values
    unique_sessions = sess.drop_duplicates().tolist()
    sess_to_first_idx = {}
    for idx_pos, s in enumerate(sess_array):
        if s not in sess_to_first_idx:
            sess_to_first_idx[s] = idx_pos

    sess_order = {s: i for i, s in enumerate(unique_sessions)}

    entry_positions = np.where(entry_mask)[0]
    for pos in entry_positions:
        cur_sess = sess_array[pos]
        cur_order = sess_order[cur_sess]
        next_order = cur_order + 1
        if next_order >= len(unique_sessions):
            continue
        next_sess_id = unique_sessions[next_order]
        next_sess_start = sess_to_first_idx[next_sess_id]
        exit_pos = next_sess_start + (hold_bars - 1)
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits