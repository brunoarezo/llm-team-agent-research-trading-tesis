import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_ma": (20, 150, "int"),
    "atr_n": (5, 30, "int"),
    "max_run": (1.0, 5.0, "float"),
}


def indicators(df, trend_ma, atr_n, max_run):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(trend_ma, min_periods=trend_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    dow = df.index.to_series().dt.dayofweek
    hour = df.index.to_series().dt.hour

    is_new_day = (dow.values != np.roll(dow.values, 1))
    is_new_day[0] = True

    session_hours = pd.Series(hour.values, index=df.index)
    day_id = pd.Series(np.cumsum(is_new_day), index=df.index)

    day_open = close.groupby(day_id).transform("first").shift(0)
    day_open_at_session_start = df.groupby(day_id.values)["open"].transform("first")

    intraday_return = (close - day_open_at_session_start) / day_open_at_session_start
    run_in_atr = intraday_return.abs() * close / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["day_open"] = day_open_at_session_start
    out["intraday_return"] = intraday_return
    out["run_in_atr"] = run_in_atr
    out["dow"] = dow.values
    out["hour"] = hour.values
    return out


def generate_signals(df, trend_ma, atr_n, max_run):
    close = df["close"]
    idx = df.index

    ind = indicators(df, trend_ma, atr_n, max_run)
    ma = ind["ma"]
    run_in_atr = ind["run_in_atr"]

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_new_day = dow.values != np.roll(dow.values, 1)
    is_new_day[0] = True
    day_id = pd.Series(np.cumsum(is_new_day), index=idx)

    us_close_hour = hour[hour.isin(range(9, 21))].max() if hour.isin(range(9, 21)).any() else None

    close_hour = 16
    open_hour = 10

    is_close_bar = hour == close_hour
    is_open_bar = hour == open_hour

    last_close_bar_per_day = pd.Series(False, index=idx)
    if is_close_bar.any():
        grp = is_close_bar.groupby(day_id.values)
        for d, sub in grp:
            true_idx = sub[sub].index
            if len(true_idx) > 0:
                last_close_bar_per_day.loc[true_idx[-1]] = True

    first_open_bar_per_day = pd.Series(False, index=idx)
    if is_open_bar.any():
        grp2 = is_open_bar.groupby(day_id.values)
        for d, sub in grp2:
            true_idx = sub[sub].index
            if len(true_idx) > 0:
                first_open_bar_per_day.loc[true_idx[0]] = True

    dow_ok = dow.isin([1, 2, 3])
    trend_ok = close > ma
    run_ok = run_in_atr <= max_run

    entries = last_close_bar_per_day & dow_ok & trend_ok & run_ok
    entries = entries.fillna(False)

    n = len(idx)
    exits = pd.Series(False, index=idx)
    entry_positions = np.flatnonzero(entries.values)
    open_positions = np.flatnonzero(first_open_bar_per_day.values)

    for pos in entry_positions:
        candidates = open_positions[open_positions > pos]
        if len(candidates) > 0:
            exits.iloc[candidates[0]] = True
        else:
            if pos + 1 < n:
                exits.iloc[pos + 1] = True

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits