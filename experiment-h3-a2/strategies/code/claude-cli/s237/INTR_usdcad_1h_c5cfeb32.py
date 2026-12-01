import numpy as np
import pandas as pd

PARAM_SPACE = {
    "rollover_hour": (18, 23, "int"),
    "disloc_mult": (0.5, 3.0, "float"),
    "vol_n": (10, 60, "int"),
    "prev_n": (3, 12, "int"),
    "hold_bars": (1, 6, "int"),
}


def _bar_return(df):
    return (df["close"] - df["open"]) / df["open"]


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _hour_history_std(bar_ret, hour_mask, vol_n):
    sparse = bar_ret[hour_mask]
    hist_std = sparse.rolling(vol_n, min_periods=max(5, vol_n // 2)).std().shift(1)
    out = pd.Series(np.nan, index=bar_ret.index)
    out.loc[hist_std.index] = hist_std.values
    return out


def _hour_history_median(values, hour_mask):
    sparse = values[hour_mask]
    hist_med = sparse.expanding(min_periods=10).median().shift(1)
    out = pd.Series(np.nan, index=values.index)
    out.loc[hist_med.index] = hist_med.values
    return out


def indicators(df, rollover_hour, disloc_mult, vol_n, prev_n, hold_bars):
    hour_mask = df.index.hour == rollover_hour

    bar_ret = _bar_return(df)
    tr = _true_range(df)

    atr_prev = tr.rolling(prev_n, min_periods=prev_n).mean().shift(1)

    rollover_vol = _hour_history_std(bar_ret, hour_mask, vol_n)
    atr_hist_median = _hour_history_median(atr_prev, hour_mask)

    dislocation_z = bar_ret / rollover_vol.replace(0, np.nan)
    midpoint = (df["high"] + df["low"]) / 2.0

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_ret
    out["true_range"] = tr
    out["atr_prev_n"] = atr_prev
    out["rollover_vol"] = rollover_vol
    out["atr_hist_median"] = atr_hist_median
    out["dislocation_z"] = dislocation_z
    out["midpoint"] = midpoint
    out["is_rollover_bar"] = hour_mask
    return out


def generate_signals(df, rollover_hour, disloc_mult, vol_n, prev_n, hold_bars):
    ind = indicators(df, rollover_hour, disloc_mult, vol_n, prev_n, hold_bars)

    hour_mask = ind["is_rollover_bar"].values
    bar_ret = ind["bar_return"].values
    rollover_vol = ind["rollover_vol"].values
    atr_prev = ind["atr_prev_n"].values
    atr_hist_median = ind["atr_hist_median"].values
    midpoint = ind["midpoint"].values

    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    open_ = df["open"].values
    n = len(df)

    valid = (
        hour_mask
        & ~np.isnan(bar_ret)
        & ~np.isnan(rollover_vol)
        & ~np.isnan(atr_prev)
        & ~np.isnan(atr_hist_median)
    )

    displaced = valid & (bar_ret < 0) & (np.abs(bar_ret) > disloc_mult * rollover_vol)
    contained = valid & (atr_prev < atr_hist_median)
    raw_signal = displaced & contained

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    for i in np.nonzero(raw_signal)[0]:
        entry_i = i + 1
        if entry_i >= n or entries[entry_i]:
            continue
        entries[entry_i] = True

        entry_price = open_[entry_i]
        vol_i = rollover_vol[i]
        stop_level = entry_price * (1.0 - disloc_mult * vol_i)
        mid = midpoint[i]

        last_j = min(entry_i + hold_bars - 1, n - 1)
        exit_done = False
        for j in range(entry_i, last_j + 1):
            if close[j] >= mid or high[j] >= mid:
                exits[j] = True
                exit_done = True
                break
            if low[j] <= stop_level:
                exits[j] = True
                exit_done = True
                break
        if not exit_done:
            exits[last_j] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits