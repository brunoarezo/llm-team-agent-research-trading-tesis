import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gamma": (0.2, 1.5, "float"),
    "rango_pct": (0.2, 0.8, "float"),
    "hold_bars": (3, 24, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "atr_n": (5, 30, "int"),
}

_SESSION_LEN = 6


def _session_ids(index):
    date = pd.Series(index.normalize(), index=index)
    is_new = date.ne(date.shift(1))
    is_new.iloc[0] = True
    session_id = is_new.cumsum()
    bar_in_session = session_id.groupby(session_id).cumcount()
    return is_new, session_id, bar_in_session


def _sp_asof(df_a, df_b):
    idx = df_a.index.union(df_b.index).sort_values()
    sp_close = df_b["close"].reindex(idx).ffill()
    return sp_close.reindex(df_a.index)


def indicators(df_a, df_b, gamma, rango_pct, hold_bars, stop_atr, atr_n):
    close_a = df_a["close"]
    high_a = df_a["high"]
    low_a = df_a["low"]

    is_new, session_id, bar_in_session = _session_ids(df_a.index)
    is_session_last = bar_in_session == (_SESSION_LEN - 1)

    session_high = high_a.groupby(session_id).cummax()
    session_low = low_a.groupby(session_id).cummin()
    session_range = (session_high - session_low) / close_a

    prev_session_close_a = close_a.shift(1).where(is_new).ffill()
    ret_jp = close_a / prev_session_close_a - 1.0

    sp_asof = _sp_asof(df_a, df_b)
    prev_session_sp = sp_asof.shift(1).where(is_new).ffill()
    ret_us = sp_asof / prev_session_sp - 1.0

    range_at_boundary = session_range.shift(1).where(is_new)
    boundary_values = range_at_boundary.dropna()
    range_threshold_boundary = boundary_values.rolling(60, min_periods=10).quantile(rango_pct)
    range_threshold = range_threshold_boundary.reindex(df_a.index).ffill()

    prev_close_a = close_a.shift(1)
    tr = pd.concat(
        [
            high_a - low_a,
            (high_a - prev_close_a).abs(),
            (low_a - prev_close_a).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df_a.index)
    out["ret_jp"] = ret_jp
    out["ret_us"] = ret_us
    out["session_range"] = session_range
    out["range_threshold"] = range_threshold
    out["atr"] = atr
    out["bar_in_session"] = bar_in_session
    out["is_session_last"] = is_session_last
    out["gap"] = ret_jp - gamma * ret_us
    return out


def generate_signals(df_a, df_b, gamma, rango_pct, hold_bars, stop_atr, atr_n):
    ind = indicators(df_a, df_b, gamma, rango_pct, hold_bars, stop_atr, atr_n)

    valid = ind["ret_us"].notna() & ind["ret_jp"].notna() & ind["range_threshold"].notna()
    contained = ind["session_range"] < ind["range_threshold"]

    long_cond = (
        ind["is_session_last"]
        & valid
        & contained
        & (ind["ret_us"] > 0)
        & (ind["ret_jp"] < gamma * ind["ret_us"])
    )
    short_cond = (
        ind["is_session_last"]
        & valid
        & contained
        & (ind["ret_us"] < 0)
        & (ind["ret_jp"] > gamma * ind["ret_us"])
    )

    entries_long = long_cond.fillna(False)
    entries_short = short_cond.fillna(False)

    n = len(df_a)
    close_a = df_a["close"]
    high_a = df_a["high"]
    low_a = df_a["low"]
    atr = ind["atr"]

    exits_long = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    for pos in np.flatnonzero(entries_long.to_numpy()):
        entry_price = close_a.iloc[pos]
        entry_atr = atr.iloc[pos]
        stop_level = entry_price - stop_atr * entry_atr if pd.notna(entry_atr) else -np.inf
        limit = min(pos + hold_bars, n - 1)
        exit_pos = limit
        for j in range(pos + 1, limit + 1):
            if low_a.iloc[j] <= stop_level:
                exit_pos = j
                break
        exits_long.iloc[exit_pos] = True

    for pos in np.flatnonzero(entries_short.to_numpy()):
        entry_price = close_a.iloc[pos]
        entry_atr = atr.iloc[pos]
        stop_level = entry_price + stop_atr * entry_atr if pd.notna(entry_atr) else np.inf
        limit = min(pos + hold_bars, n - 1)
        exit_pos = limit
        for j in range(pos + 1, limit + 1):
            if high_a.iloc[j] >= stop_level:
                exit_pos = j
                break
        exits_short.iloc[exit_pos] = True

    return entries_long, exits_long, entries_short, exits_short