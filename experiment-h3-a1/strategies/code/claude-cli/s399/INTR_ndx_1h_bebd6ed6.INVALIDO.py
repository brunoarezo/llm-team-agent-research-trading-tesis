import pandas as pd
import numpy as np

PARAM_SPACE = {
    "week_days": (1, 3, "int"),
    "entry_bar_idx": (0, 1, "int"),
    "open_weak": (0.5, 2.0, "float"),
    "vol_len": (35, 140, "int"),
    "hold_target": (0.5, 2.0, "float"),
}


def _session_bar_idx(df):
    day = df.index.normalize()
    grp = day.values
    change = np.ones(len(df), dtype=bool)
    if len(df) > 0:
        change[1:] = grp[1:] != grp[:-1]
    session_id = np.cumsum(change)
    idx = np.zeros(len(df), dtype=int)
    counter = 0
    prev_sid = None
    for i, sid in enumerate(session_id):
        if sid != prev_sid:
            counter = 0
            prev_sid = sid
        idx[i] = counter
        counter += 1
    return pd.Series(idx, index=df.index), pd.Series(session_id, index=df.index)


def indicators(df, week_days, entry_bar_idx, open_weak, vol_len, hold_target):
    close = df["close"]
    ret = close.pct_change()

    bar_idx, session_id = _session_bar_idx(df)

    vol = ret.rolling(vol_len, min_periods=vol_len).std()
    # volatility measured BEFORE the entry bar (use value as of previous bar)
    vol_prev = vol.shift(1)

    sma200 = close.rolling(200, min_periods=200).mean()

    dow = df.index.dayofweek  # 0=Mon

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["bar_idx"] = bar_idx
    out["session_id"] = session_id
    out["vol_prev"] = vol_prev
    out["sma200"] = sma200
    out["dow"] = dow
    out["entry_threshold"] = -open_weak * vol_prev
    out["hold_threshold"] = hold_target * vol_prev
    return out


def generate_signals(df, week_days, entry_bar_idx, open_weak, vol_len, hold_target):
    close = df["close"]
    ind = indicators(df, week_days, entry_bar_idx, open_weak, vol_len, hold_target)

    bar_idx = ind["bar_idx"]
    session_id = ind["session_id"]
    ret = ind["ret"]
    vol_prev = ind["vol_prev"]
    sma200 = ind["sma200"]
    dow = ind["dow"]

    is_entry_bar = bar_idx == entry_bar_idx
    is_eligible_dow = dow < week_days  # dow 0..week_days-1
    weak_open = ret < (-open_weak * vol_prev)
    above_sma = close > sma200

    entries = is_entry_bar & is_eligible_dow & weak_open & above_sma
    entries = entries.fillna(False)

    # last bar of each session: identify by comparing session_id to session_id shifted -1
    # without using future data directly on price, we compute "is last bar" using
    # the next bar's session id (structural, not price/future-looking)
    next_session_id = session_id.shift(-1)
    is_last_bar_of_session = (next_session_id != session_id) | next_session_id.isna()

    # recovery exit: price has recovered hold_target * vol_prev_at_entry since entry.
    # We track entry price/threshold per session by forward-filling values set at entry bars.
    entry_price = close.where(entries).reindex(df.index)
    entry_price = entry_price.groupby(session_id).ffill()
    hold_thr = ind["hold_threshold"].where(entries).reindex(df.index)
    hold_thr = hold_thr.groupby(session_id).ffill()

    recovered = (entry_price.notna()) & (close >= entry_price * (1 + hold_thr.abs()))

    exits = is_last_bar_of_session | recovered
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits