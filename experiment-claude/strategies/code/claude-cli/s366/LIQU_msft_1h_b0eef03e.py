import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_gap": (0.3, 2.5, "float"),
    "ventana_atr": (5, 30, "int"),
    "hold_max": (2, 12, "int"),
    "confirm_bars": (1, 5, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, k_gap, ventana_atr, hold_max, confirm_bars):
    sess = _session_id(df.index)
    is_first_bar = sess.ne(sess.shift(1))

    prev_close_session = df["close"].where(is_first_bar.shift(-1).fillna(False).astype(bool))
    # Alternative robust computation: last close of previous session carried forward
    last_close_of_session = df["close"].where(sess.ne(sess.shift(-1)))
    prev_session_close = last_close_of_session.ffill().shift(1)
    prev_session_close = prev_session_close.where(is_first_bar)

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(ventana_atr, min_periods=ventana_atr).mean()
    atr_rel = (atr / df["close"].shift(1)).shift(1)

    gap = (df["open"] / prev_session_close - 1.0)
    gap = gap.where(is_first_bar)

    bar_pos = sess.groupby(sess).cumcount()
    bar_pos.index = df.index

    gap_threshold = -k_gap * atr_rel

    gap_filled = gap.ffill()
    threshold_filled = gap_threshold.ffill()
    prev_close_filled = prev_session_close.ffill()
    is_first_filled = is_first_bar.astype(int)
    bar_in_session = bar_pos

    out = pd.DataFrame(
        {
            "gap": gap,
            "gap_filled": gap_filled,
            "gap_threshold": gap_threshold,
            "threshold_filled": threshold_filled,
            "atr_rel": atr_rel,
            "prev_session_close": prev_close_filled,
            "is_first_bar": is_first_filled,
            "bar_in_session": bar_in_session,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_gap, ventana_atr, hold_max, confirm_bars):
    ind = indicators(df, k_gap, ventana_atr, hold_max, confirm_bars)
    sess = _session_id(df.index)

    bar_in_session = ind["bar_in_session"]
    gap_event = (ind["is_first_bar"] == 1) & (ind["gap"] < ind["gap_threshold"])

    gap_event_shifted = gap_event.shift(confirm_bars).fillna(False).astype(bool)
    same_session_as_event = sess.eq(sess.shift(confirm_bars))
    is_entry_bar = bar_in_session == confirm_bars

    entries = gap_event_shifted & same_session_as_event & is_entry_bar
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    prev_close = ind["prev_session_close"]
    close = df["close"]
    sess_vals = sess.values
    entries_idx = np.flatnonzero(entries.values)

    for start_pos in entries_idx:
        target = prev_close.iloc[start_pos]
        this_session = sess_vals[start_pos]
        exit_pos = None
        max_pos = min(n - 1, start_pos + hold_max)
        for pos in range(start_pos + 1, max_pos + 1):
            if sess_vals[pos] != this_session:
                exit_pos = pos - 1 if pos - 1 > start_pos else pos
                exit_pos = pos - 1
                break
            if close.iloc[pos] >= target:
                exit_pos = pos
                break
        if exit_pos is None:
            exit_pos = max_pos
            if sess_vals[exit_pos] != this_session:
                back = exit_pos
                while back > start_pos and sess_vals[back] != this_session:
                    back -= 1
                exit_pos = back
        if exit_pos <= start_pos:
            exit_pos = min(start_pos + 1, n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits