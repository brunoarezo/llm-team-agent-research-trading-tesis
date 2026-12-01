import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sep_bars": (2, 8, "int"),
    "tol_atr": (0.1, 0.6, "float"),
    "atr_len": (10, 30, "float"),
    "vol_min": (0.7, 1.3, "float"),
    "objetivo_atr": (0.6, 2.0, "float"),
}

STOP_ATR = 0.65
HOLD_MAX = 6


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    n = max(int(round(atr_len)), 1)
    return tr.ewm(span=n, min_periods=n, adjust=False).mean()


def indicators(df, sep_bars, tol_atr, atr_len, vol_min, objetivo_atr):
    out = pd.DataFrame(index=df.index)

    atr = _atr(df, atr_len)
    out["atr"] = atr

    session_id = df.index.normalize()
    same_session = session_id.to_series(index=df.index).eq(
        session_id.to_series(index=df.index).shift(1)
    )
    new_session = ~same_session
    new_session.iloc[0] = True
    sess_group = new_session.cumsum()
    out["sess_group"] = sess_group

    # Running session low using only bars strictly before current (shifted),
    # so it never includes the current bar's own low.
    prev_low_shifted = df["low"].shift(1)
    sess_min_prev = prev_low_shifted.groupby(sess_group).cummin()
    out["sess_min_prev"] = sess_min_prev

    # Bar index within the session (0-based), to enforce separation.
    bar_in_session = df.groupby(sess_group).cumcount()
    out["bar_in_session"] = bar_in_session

    # Track the bar-offset at which sess_min_prev was set, approximated by
    # counting how many bars ago the running min changed. We compute this by
    # comparing sess_min_prev to the running min shifted by sep_bars bars ago
    # within the same session: i.e., the min over bars further than sep_bars back.
    sep = max(int(round(sep_bars)), 1)
    # low shifted by 'sep' additional bars, used to build a min that excludes
    # the most recent `sep` bars (relative to current bar, already causal).
    low_shift_sep = df["low"].shift(sep)
    # cumulative-min restricted to bars at least `sep` bars before current,
    # within the same session. Build via groupby cummin on shifted series,
    # but we need the session id aligned to the shifted position; since a
    # shift by sep bars can cross session boundaries, mask those out.
    sess_group_shifted = pd.Series(sess_group, index=df.index).shift(sep)
    valid_sep = sess_group_shifted == sess_group
    low_shift_sep_masked = low_shift_sep.where(valid_sep)
    # cummin over this masked, shifted series, grouped by session
    far_min = low_shift_sep_masked.groupby(sess_group).cummin()
    out["far_min"] = far_min

    # vol ratio: current ATR vs ATR 20 sessions ago (using prior session's
    # last available ATR, strictly causal: previous session's close-of-session ATR)
    atr_at_bar = atr.copy()
    session_last_atr = atr_at_bar.groupby(sess_group).transform("last")
    # map each session_group to its "session-level" ATR (last bar of session);
    # but to avoid lookahead we instead use the ATR value of the immediately
    # preceding bar of the previous session (i.e. shift at group boundary).
    # Simplify: build per-session last ATR series indexed by session id using
    # only completed (prior) sessions.
    session_ids_sorted = sorted(pd.unique(sess_group))
    session_last_atr_map = {}
    # last ATR value within each session (using the full session since by the
    # time we need it, that session is already fully in the past)
    grp_last = atr.groupby(sess_group).last()
    for sid in session_ids_sorted:
        session_last_atr_map[sid] = grp_last.get(sid, np.nan)

    n_sess_back = 20
    sess_ids_arr = np.array(session_ids_sorted)
    ref_atr_per_session = {}
    for i, sid in enumerate(sess_ids_arr):
        j = i - n_sess_back
        if j >= 0:
            ref_atr_per_session[sid] = session_last_atr_map[sess_ids_arr[j]]
        else:
            ref_atr_per_session[sid] = np.nan
    ref_atr = sess_group.map(ref_atr_per_session) if hasattr(sess_group, "map") else pd.Series(sess_group).map(ref_atr_per_session)
    ref_atr = pd.Series(ref_atr.values, index=df.index) if not isinstance(ref_atr, pd.Series) else ref_atr
    # ensure proper index alignment
    ref_atr = pd.Series([ref_atr_per_session[s] for s in sess_group], index=df.index)

    vol_ratio = atr / ref_atr.replace(0, np.nan)
    out["vol_ratio"] = vol_ratio

    out["objetivo_atr_level"] = objetivo_atr * atr
    out["tol_atr_level"] = tol_atr * atr

    return out


def generate_signals(df, sep_bars, tol_atr, atr_len, vol_min, objetivo_atr):
    ind = indicators(df, sep_bars, tol_atr, atr_len, vol_min, objetivo_atr)

    atr = ind["atr"]
    far_min = ind["far_min"]
    vol_ratio = ind["vol_ratio"]
    sess_group = ind["sess_group"]
    bar_in_session = ind["bar_in_session"]

    low = df["low"]
    high = df["high"]
    close = df["close"]
    open_ = df["open"]

    L = far_min

    cond_retest = low <= (L + tol_atr * atr)
    cond_not_broken = low >= (L - tol_atr * atr)
    cond_rejection = (close > open_) & (close > (high + low) / 2.0)
    cond_vol = vol_ratio > vol_min
    cond_valid_L = L.notna() & atr.notna() & vol_ratio.notna()
    sep = max(int(round(sep_bars)), 1)
    cond_enough_bars = bar_in_session >= sep

    entries = cond_retest & cond_not_broken & cond_rejection & cond_vol & cond_valid_L & cond_enough_bars
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    sess_arr = sess_group.values
    entry_idx = np.where(entries.values)[0]

    close_arr = close.values
    high_arr = high.values
    low_arr = low.values
    atr_arr = atr.values
    L_arr = L.values

    last_bar_of_session = (sess_group != sess_group.shift(-1).reindex(sess_group.index))
    last_bar_of_session.iloc[-1] = True
    last_bar_arr = last_bar_of_session.values

    hold_max = HOLD_MAX
    stop_atr = STOP_ATR

    for i in entry_idx:
        entry_price = close_arr[i]
        atr_i = atr_arr[i]
        L_i = L_arr[i]
        if not np.isfinite(atr_i) or not np.isfinite(L_i):
            continue
        target_price = entry_price + objetivo_atr * atr_i
        stop_level = L_i - stop_atr * atr_i
        sess_i = sess_arr[i]

        exit_set = False
        for k in range(1, hold_max + 1):
            j = i + k
            if j >= n:
                exit_set = True
                exits.iloc[n - 1] = True
                exit_set = True
                break
            if sess_arr[j] != sess_i:
                exit_set = True
                exits.iloc[j - 1] = True
                break
            if high_arr[j] >= target_price:
                exits.iloc[j] = True
                exit_set = True
                break
            if close_arr[j] < stop_level:
                exits.iloc[j] = True
                exit_set = True
                break
            if last_bar_arr[j]:
                exits.iloc[j] = True
                exit_set = True
                break
            if k == hold_max:
                exits.iloc[j] = True
                exit_set = True
                break
        if not exit_set:
            exits.iloc[min(i + hold_max, n - 1)] = True

    return entries, exits