import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_thr": (0.001, 0.02, "float"),
    "range_mult": (0.8, 2.5, "float"),
    "last_n": (5, 60, "int"),
    "hold_bars": (1, 5, "int"),
    "use_stop": (0, 1, "int"),
}


def _session_hour(df):
    idx = df.index
    if hasattr(idx, "hour"):
        return pd.Series(idx.hour, index=df.index)
    return pd.Series(pd.to_datetime(idx).hour, index=df.index)


def indicators(df, ret_thr, range_mult, last_n, hold_bars, use_stop):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    hour = _session_hour(df)
    date = pd.Series(df.index.date, index=df.index)

    is_first_bar = (date != date.shift(1))

    first_ret = pd.Series(np.nan, index=df.index)
    first_range = pd.Series(np.nan, index=df.index)
    first_low = pd.Series(np.nan, index=df.index)

    fr = np.where(open_ != 0, (close - open_) / open_, np.nan)
    fr = pd.Series(fr, index=df.index)
    frange = high - low

    first_ret[is_first_bar] = fr[is_first_bar]
    first_range[is_first_bar] = frange[is_first_bar]
    first_low[is_first_bar] = low[is_first_bar]

    first_ret = first_ret.ffill()
    first_range_series = first_range.ffill()
    first_low_ffill = first_low.ffill()

    avg_first_range_hist = first_range.shift(1).rolling(
        window=last_n, min_periods=1
    ).mean().ffill()

    bar_in_session = pd.Series(np.nan, index=df.index)
    counter = 0
    prev_date = None
    vals = []
    for d in date:
        if d != prev_date:
            counter = 0
            prev_date = d
        vals.append(counter)
        counter += 1
    bar_in_session = pd.Series(vals, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["first_bar_return"] = first_ret
    out["first_bar_range"] = first_range_series
    out["avg_first_range_hist"] = avg_first_range_hist
    out["first_bar_low"] = first_low_ffill
    out["bar_in_session"] = bar_in_session
    out["range_ratio"] = first_range_series / avg_first_range_hist.replace(0, np.nan)

    return out


def generate_signals(df, ret_thr, range_mult, last_n, hold_bars, use_stop):
    ind = indicators(df, ret_thr, range_mult, last_n, hold_bars, use_stop)
    close = df["close"]

    is_second_bar = ind["bar_in_session"] == 1

    weak_open = ind["first_bar_return"] < -ret_thr
    wide_range = ind["first_bar_range"] > (range_mult * ind["avg_first_range_hist"])

    entries = is_second_bar & weak_open & wide_range
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(entries.values)[0]
    for pos in entry_positions:
        target = pos + hold_bars
        exit_pos = None
        if use_stop == 1:
            stop_level = ind["first_bar_low"].iloc[pos]
            for j in range(pos + 1, min(target, n - 1) + 1):
                if j >= n:
                    break
                if close.iloc[j] < stop_level:
                    exit_pos = j
                    break
        if exit_pos is None:
            exit_pos = min(target, n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits