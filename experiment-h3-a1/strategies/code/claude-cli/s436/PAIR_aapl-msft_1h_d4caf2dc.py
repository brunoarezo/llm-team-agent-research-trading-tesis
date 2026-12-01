import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_div_min": (0.001, 0.015, "float"),
    "gap_div_max": (0.015, 0.08, "float"),
    "exit_frac": (0.1, 0.9, "float"),
    "max_hold_bars": (2, 10, "int"),
}


def _session_ids(index):
    return pd.Series(index.date, index=index)


def _first_bar_mask(index):
    sess = _session_ids(index)
    return sess != sess.shift(1)


def _prev_session_last_close(close, index):
    sess = _session_ids(index)
    # close of the last bar of the previous session, available at the first
    # bar of the current session (uses only past, already-closed bars)
    prev_close = close.shift(1)
    is_first = sess != sess.shift(1)
    out = pd.Series(np.nan, index=index)
    out[is_first] = prev_close[is_first]
    out = out.ffill()
    return out, is_first


def indicators(df_a, df_b, gap_div_min, gap_div_max, exit_frac, max_hold_bars):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)
    open_a = df_a["open"].reindex(idx)
    open_b = df_b["open"].reindex(idx)

    prev_close_a, is_first = _prev_session_last_close(close_a, idx)
    prev_close_b, _ = _prev_session_last_close(close_b, idx)

    # gap return per leg, only defined/valid at first bar of each session,
    # forward-filled through the session for reference (uses only past data)
    gap_a = (open_a / prev_close_a - 1.0)
    gap_b = (open_b / prev_close_b - 1.0)
    gap_a = gap_a.where(is_first)
    gap_b = gap_b.where(is_first)
    gap_a_ff = gap_a.ffill()
    gap_b_ff = gap_b.ffill()

    gap_diff = gap_a_ff - gap_b_ff

    # relative cumulative return of each leg since the entry (session) open,
    # used at exit to measure how much the divergence has closed
    sess = _session_ids(idx)
    sess_open_a = open_a.where(is_first).ffill()
    sess_open_b = open_b.where(is_first).ffill()
    ret_a_since_open = close_a / sess_open_a - 1.0
    ret_b_since_open = close_b / sess_open_b - 1.0
    live_diff = ret_a_since_open - ret_b_since_open

    bar_in_session = sess.groupby(sess).cumcount() if False else None
    # bar count within session since first bar (0-based)
    sess_vals = sess.values
    counts = np.zeros(len(sess_vals), dtype=int)
    c = 0
    prev = None
    for i, s in enumerate(sess_vals):
        if s != prev:
            c = 0
        else:
            c += 1
        counts[i] = c
        prev = s
    bars_since_open = pd.Series(counts, index=idx)

    df = pd.DataFrame({
        "gap_a": gap_a_ff,
        "gap_b": gap_b_ff,
        "gap_diff": gap_diff,
        "is_first_bar": is_first,
        "live_diff": live_diff,
        "bars_since_open": bars_since_open,
    }, index=idx)
    return df


def generate_signals(df_a, df_b, gap_div_min, gap_div_max, exit_frac, max_hold_bars):
    ind = indicators(df_a, df_b, gap_div_min, gap_div_max, exit_frac, max_hold_bars)
    idx = ind.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    sess = _session_ids(idx)
    is_first = ind["is_first_bar"].values
    gap_diff = ind["gap_diff"].values
    live_diff = ind["live_diff"].values
    bars_since_open = ind["bars_since_open"].values

    n = len(idx)
    sess_vals = sess.values

    position = 0  # 0 none, 1 long spread, -1 short spread
    entry_gap_diff = 0.0
    entry_bar = -1

    for i in range(n):
        new_session = is_first[i]

        # forced exit at session boundary (previous session ends before this
        # new session's first bar) or at the last bar is handled by detecting
        # the next bar being a new session; here we also force exit at the
        # end of each session via lookahead-free rule: exit happens on the
        # bar where position was opened if boundary reached, but since we
        # cannot peek forward, we instead force-close whenever a new session
        # starts (meaning previous session's last bar should have been exited
        # already by max_hold or exit_frac; as a safety net we close here).
        if new_session and position != 0:
            if position == 1:
                exits_long.iloc[i - 1] = True
            elif position == -1:
                exits_short.iloc[i - 1] = True
            position = 0
            entry_bar = -1

        if position == 0:
            if new_session:
                gd = gap_diff[i]
                if not np.isnan(gd) and abs(gd) <= gap_div_max:
                    if gd <= -gap_div_min:
                        entries_long.iloc[i] = True
                        position = 1
                        entry_gap_diff = gd
                        entry_bar = i
                    elif gd >= gap_div_min:
                        entries_short.iloc[i] = True
                        position = -1
                        entry_gap_diff = gd
                        entry_bar = i
        else:
            held = bars_since_open[i] - bars_since_open[entry_bar]
            ld = live_diff[i]
            closed_frac = None
            if entry_gap_diff != 0 and not np.isnan(ld):
                # how much of the initial divergence remains in the
                # relative performance between the two legs
                remaining = ld / entry_gap_diff
                closed_frac = 1.0 - remaining

            should_exit = False
            if closed_frac is not None and closed_frac >= exit_frac:
                should_exit = True
            if held >= max_hold_bars:
                should_exit = True

            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                elif position == -1:
                    exits_short.iloc[i] = True
                position = 0
                entry_bar = -1

    # close any open position at the very last bar
    if position == 1:
        exits_long.iloc[-1] = True
    elif position == -1:
        exits_short.iloc[-1] = True

    return entries_long, exits_long, entries_short, exits_short