import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sep_bars": (2, 8, "int"),
    "tol_atr": (0.1, 0.5, "float"),
    "atr_len": (10, 50, "int"),
    "hold_bars": (1, 8, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, sep_bars, tol_atr, atr_len, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    sess = _session_id(df.index)
    grp = sess.groupby(sess)

    # running min/max of session low/high using only bars strictly prior to current bar
    sess_low_prior = low.groupby(sess).apply(lambda s: s.shift(1).cummin())
    sess_low_prior.index = df.index
    sess_high_prior = high.groupby(sess).apply(lambda s: s.shift(1).cummax())
    sess_high_prior.index = df.index

    # bar count within session (1-based), to know how many prior bars exist and
    # to locate the bar index at which the session low was first set
    bar_pos = sess.groupby(sess).cumcount() + 1
    bar_pos.index = df.index

    # position (within-session index) at which the running prior-min was achieved
    # approximate via tracking argmin of low shifted, using expanding idxmin per session
    def _argmin_pos(s):
        shifted = s.shift(1)
        pos = pd.Series(range(1, len(s) + 1), index=s.index)
        running_argmin_val = shifted.cummin()
        # position of the running min: find last position where shifted == running_argmin_val
        res = pd.Series(index=s.index, dtype=float)
        best_pos = np.nan
        best_val = np.inf
        for i in range(len(s)):
            v = shifted.iloc[i]
            if pd.notna(v) and v < best_val:
                best_val = v
                best_pos = pos.iloc[i]
            res.iloc[i] = best_pos
        return res

    low_min_pos = low.groupby(sess).apply(_argmin_pos)
    low_min_pos.index = df.index

    dist_to_sess_low = close - sess_low_prior  # informational continuous value
    bars_since_sess_low = bar_pos - low_min_pos

    out = pd.DataFrame(
        {
            "atr": atr,
            "sess_low_prior": sess_low_prior,
            "sess_high_prior": sess_high_prior,
            "bar_pos": bar_pos,
            "bars_since_sess_low": bars_since_sess_low,
            "dist_to_sess_low": dist_to_sess_low,
            "retest_dist_atr": (low - sess_low_prior) / atr,
        }
    )
    return out


def generate_signals(df, sep_bars, tol_atr, atr_len, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    ind = indicators(df, sep_bars, tol_atr, atr_len, hold_bars)
    atr = ind["atr"]
    sess_low_prior = ind["sess_low_prior"]
    sess_high_prior = ind["sess_high_prior"]
    bars_since_sess_low = ind["bars_since_sess_low"]

    sess = _session_id(df.index)

    has_prior = sess_low_prior.notna() & atr.notna() & (atr > 0)
    enough_sep = bars_since_sess_low >= sep_bars

    retest = (low - sess_low_prior).abs() <= (tol_atr * atr)
    no_break = low >= (sess_low_prior - tol_atr * atr)
    bullish_rejection = (close > open_) & (close > (high + low) / 2.0)

    entries = has_prior & enough_sep & retest & no_break & bullish_rejection
    entries = entries.fillna(False)

    # exits: hold_bars after entry (using integer position), or close >= sess_high_prior,
    # or last bar of session
    n = len(df)
    pos = np.arange(n)
    sess_codes = sess.values
    is_last_bar_of_session = np.empty(n, dtype=bool)
    for i in range(n):
        if i == n - 1 or sess_codes[i] != sess_codes[i + 1]:
            is_last_bar_of_session[i] = True
        else:
            is_last_bar_of_session[i] = False
    is_last_bar_of_session = pd.Series(is_last_bar_of_session, index=df.index)

    target_hit = (close >= sess_high_prior).fillna(False)

    exits = pd.Series(False, index=df.index)
    entry_positions = np.where(entries.values)[0]

    for ep in entry_positions:
        exit_pos = min(ep + hold_bars, n - 1)
        # find earliest bar between ep+1 and exit_pos where target_hit or last bar of session
        done = False
        for j in range(ep + 1, exit_pos + 1):
            if target_hit.iloc[j] or is_last_bar_of_session.iloc[j]:
                exits.iloc[j] = True
                done = True
                break
            if sess_codes[j] != sess_codes[ep]:
                # crossed into new session before hitting target/hold: force exit at
                # last bar of entry's session
                exits.iloc[j - 1] = True if j - 1 >= ep + 1 else exits.iloc[j - 1]
                done = True
                break
        if not done:
            exits.iloc[exit_pos] = True

    exits = exits.fillna(False)
    return entries, exits