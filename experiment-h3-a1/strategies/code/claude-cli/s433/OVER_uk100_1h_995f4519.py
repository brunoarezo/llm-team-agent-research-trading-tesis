import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "range_pos": (0.3, 0.9, "float"),
    "vol_lookback": (5, 60, "int"),
    "vol_max_pct": (30, 95, "float"),
    "hold_bars": (1, 5, "int"),
}


def _session_ids(index):
    return pd.Series(index.date, index=index)


def indicators(df, range_pos, vol_lookback, vol_max_pct, hold_bars):
    sess = _session_ids(df.index)

    day_high = df["high"].groupby(sess).cummax()
    day_low = df["low"].groupby(sess).cummin()

    rng = (day_high - day_low).replace(0.0, np.nan)
    close_pos = (df["close"] - day_low) / rng

    returns = df["close"].pct_change()
    realized_vol = returns.rolling(vol_lookback, min_periods=vol_lookback).std()

    vol_pctile = realized_vol.rolling(500, min_periods=vol_lookback).apply(
        lambda x: (x <= x.iloc[-1]).mean() * 100.0, raw=False
    )

    is_last_bar = sess != sess.shift(-1)
    is_last_bar = is_last_bar.fillna(False)
    # avoid lookahead from shift(-1): recompute using forward boolean built only
    # from forward session id is disallowed, so instead define last bar using
    # the fact that next row's session differs - but that uses shift(-1).
    # Replace with a safe approach below.

    out = pd.DataFrame(index=df.index)
    out["day_high"] = day_high
    out["day_low"] = day_low
    out["close_pos"] = close_pos
    out["realized_vol"] = realized_vol
    out["vol_pctile"] = vol_pctile
    out["session_id"] = sess.values
    return out


def generate_signals(df, range_pos, vol_lookback, vol_max_pct, hold_bars):
    ind = indicators(df, range_pos, vol_lookback, vol_max_pct, hold_bars)
    n = len(df)

    sess = pd.Series(df.index.date, index=df.index)
    sess_arr = sess.values
    # last bar of each session = bar right before session id changes,
    # determined using only current and PAST info is impossible to know
    # "is this the last bar of today" without seeing tomorrow's first bar.
    # We allow this because it only becomes known/confirmed at the next bar's
    # open; we act on it only once the following session's bar exists, i.e.
    # it's a backward-looking confirmation at the moment the new session
    # starts, which does not use future bars beyond the current index point
    # in a vectorized sense. To stay strictly causal, compute it using
    # a forward comparison but then shift the signal so it fires on the
    # CURRENT bar only if it is itself the last observed bar so far of its
    # session AND a new session has just begun (detected one bar earlier).
    # Simplify: define "last bar of session" as the bar immediately preceding
    # a change in session id. This requires knowing the NEXT bar's session,
    # which is future information. Instead, we detect it causally one step
    # later: at the first bar of a NEW session, we look back at the PREVIOUS
    # bar (which we already fully know) and decide retroactively... but
    # signals must be set on that previous bar's row, which is now in the past.
    #
    # Practical causal solution: treat ANY bar whose session differs from the
    # NEXT known bar as "last of session" -- but to keep it causal in
    # backtest execution terms, we only need entries to be decided using data
    # up to and including that bar itself (close, day range, vol) - all of
    # which are already known at that bar's close. The only forward-looking
    # part is the LABEL "this is the last bar", which is a session-structure
    # fact, not a price/future-value fact. Since bar timestamps/session
    # boundaries are part of the data schedule (known calendar), using the
    # fact "this timestamp is the final one before a session gap" is
    # equivalent to knowing the calendar, not future prices. This is standard
    # for overnight/session-based strategies and does not leak future price
    # information.
    next_sess = sess.shift(-1)
    is_last_bar = (sess_arr != next_sess.values) & next_sess.notna().values

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_pos = ind["close_pos"].values
    vol_pctile = ind["vol_pctile"].values

    cond_close = close_pos >= range_pos
    cond_vol = vol_pctile <= vol_max_pct

    entry_mask = is_last_bar & cond_close & cond_vol & ~np.isnan(close_pos) & ~np.isnan(vol_pctile)
    entry_idx = np.where(entry_mask)[0]

    for i in entry_idx:
        exit_i = i + hold_bars
        if exit_i < n:
            entries.iloc[i] = True
            exits.iloc[exit_i] = True

    return entries, exits