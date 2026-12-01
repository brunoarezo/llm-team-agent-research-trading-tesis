import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_min": (0.1, 1.5, "float"),
    "recup_min": (0.4, 0.9, "float"),
    "hold_max": (2, 6, "int"),
    "atr_period": (7, 21, "int"),
}

EPS = 1e-9


def _session_id(index):
    return pd.Series(index.date, index=index)


def _session_first_flags(session):
    return session.ne(session.shift(1))


def indicators(df, gap_min, recup_min, hold_max, atr_period):
    session = _session_id(df.index)
    is_first = _session_first_flags(session)

    # Previous session's last close, known as soon as the new session's
    # first bar opens (it is the close of the bar immediately before it).
    prev_session_last_close = df["close"].shift(1)

    # True range and ATR, computed only on past/closed bars.
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    # ATR used for the gap condition must reflect only bars strictly before
    # the current (first) bar of the session, so shift by 1.
    atr_prev = atr.shift(1)
    atr_pct = atr_prev / prev_close.replace(0, np.nan)

    gap = np.where(
        is_first,
        df["open"] / prev_session_last_close.replace(0, np.nan) - 1.0,
        np.nan,
    )
    gap = pd.Series(gap, index=df.index)

    rng = df["high"] - df["low"]
    recup = np.where(
        is_first,
        (df["close"] - df["low"]) / (rng + EPS),
        np.nan,
    )
    recup = pd.Series(recup, index=df.index)

    out = pd.DataFrame(
        {
            "is_first_bar": is_first.astype(float),
            "gap": gap,
            "recup": recup,
            "atr_pct": atr_pct,
            "session_id": session.astype(str),
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_min, recup_min, hold_max, atr_period):
    ind = indicators(df, gap_min, recup_min, hold_max, atr_period)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    session = _session_id(df.index)
    is_first = ind["is_first_bar"].astype(bool)

    # Condition evaluated on the first bar of each session using only data
    # available up to and including that bar's close (gap uses previous
    # session's close and atr computed from strictly prior bars).
    gap_ok = ind["gap"] < -gap_min * ind["atr_pct"]
    recup_ok = ind["recup"] > recup_min
    guard_ok = df["close"] > df["low"]

    signal_on_first_bar = is_first & gap_ok & recup_ok & guard_ok

    pos_idx = np.arange(n)
    sess_vals = session.values

    # Precompute session boundaries: for each position, the index of the
    # last bar of that same session (only known once we scan forward, but
    # this is used purely for exit placement relative to entry, not for
    # generating the entry signal itself based on future info).
    # Build array of session end positions.
    session_end_pos = np.empty(n, dtype=int)
    current_end = n - 1
    for i in range(n - 1, -1, -1):
        if i < n - 1 and sess_vals[i] != sess_vals[i + 1]:
            current_end = i
        session_end_pos[i] = current_end

    signal_positions = np.where(signal_on_first_bar.values)[0]

    for sig_pos in signal_positions:
        entry_pos = sig_pos + 1
        if entry_pos >= n:
            continue
        # Entry must still be within the same session as the signal bar.
        if sess_vals[entry_pos] != sess_vals[sig_pos]:
            continue
        entries.iloc[entry_pos] = True

        sess_end = session_end_pos[entry_pos]
        hold_exit_pos = entry_pos + hold_max
        exit_pos = min(sess_end, hold_exit_pos)
        if exit_pos >= n:
            exit_pos = n - 1
        exits.iloc[exit_pos] = True

    return entries, exits