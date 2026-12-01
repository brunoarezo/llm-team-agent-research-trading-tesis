import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.15, 1.2, "float"),
    "gap_max": (1.5, 5.0, "float"),
    "frac_rec": (0.3, 0.8, "float"),
    "hold_bars": (2, 6, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, gap_min, gap_max, frac_rec, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sess = _session_id(df.index)
    is_first_bar = sess.ne(sess.shift(1))
    is_first_bar.iloc[0] = True

    # ATR(14) computed on bars strictly prior to current bar (no lookahead)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_abs = tr.rolling(14, min_periods=14).mean().shift(1)
    atr_frac = atr_abs / prev_close

    # last close of the previous session, forward-filled only using past bars
    last_close_prev_session = close.shift(1).where(is_first_bar.shift(1).fillna(False).infer_objects(copy=False))
    last_close_prev_session = last_close_prev_session.ffill()
    # align: for a first bar, the "previous session close" is the close right before it,
    # which is simply close.shift(1) at that position.
    ref_close = pd.Series(np.nan, index=df.index)
    ref_close[is_first_bar] = prev_close[is_first_bar]
    ref_close = ref_close.ffill()

    gap = np.where(is_first_bar, (open_ / ref_close) - 1.0, np.nan)
    gap = pd.Series(gap, index=df.index)

    bar_range = (high - low)
    frac_recovery = (close - low) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar
    out["atr_frac"] = atr_frac
    out["gap"] = gap
    out["frac_recovery"] = frac_recovery
    out["gap_threshold_min"] = gap_min * atr_frac
    out["gap_threshold_max"] = gap_max * atr_frac
    out["session_id"] = sess
    return out


def generate_signals(df, gap_min, gap_max, frac_rec, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, gap_min, gap_max, frac_rec, hold_bars, stop_atr)
    is_first_bar = ind["is_first_bar"]
    gap = ind["gap"]
    atr_frac = ind["atr_frac"]
    frac_recovery = ind["frac_recovery"]
    sess = ind["session_id"]

    valid = is_first_bar & atr_frac.notna() & gap.notna() & frac_recovery.notna()

    cond_a = gap < -gap_min * atr_frac
    cond_b = gap > -gap_max * atr_frac
    cond_c = frac_recovery > frac_rec

    entry_signal = valid & cond_a & cond_b & cond_c

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    sess_values = sess.values
    entry_idx = np.where(entry_signal.values)[0]

    # bar index within each session (position of first bar per session)
    first_bar_positions = np.where(is_first_bar.values)[0]
    # build a mapping from session start position to the list of positions in that session
    # session length via next first-bar position boundary
    first_bar_pos_arr = first_bar_positions
    session_end_pos = {}
    for i, pos in enumerate(first_bar_pos_arr):
        end_pos = (first_bar_pos_arr[i + 1] - 1) if i + 1 < len(first_bar_pos_arr) else (n - 1)
        session_end_pos[pos] = end_pos

    active_position = False
    entry_i = None
    stop_level = None
    exit_target_i = None
    session_last_i = None

    for i in range(n):
        if active_position:
            # check stop: close below entry-bar low minus stop_atr*ATR
            if close.iloc[i] < stop_level:
                exits.iloc[i] = True
                active_position = False
                continue
            if i >= exit_target_i or i >= session_last_i:
                exits.iloc[i] = True
                active_position = False
                continue

        if not active_position and entry_signal.iloc[i]:
            entries.iloc[i] = True
            active_position = True
            entry_i = i
            entry_low = low.iloc[i]
            atr_val = atr_frac.iloc[i] * close.iloc[i]
            stop_level = entry_low - stop_atr * atr_val
            exit_target_i = min(i + hold_bars, n - 1)
            session_last_i = session_end_pos.get(
                first_bar_pos_arr[np.searchsorted(first_bar_pos_arr, i, side="right") - 1],
                n - 1,
            )
            if entry_i >= session_last_i:
                exits.iloc[i] = True
                active_position = False

    return entries, exits