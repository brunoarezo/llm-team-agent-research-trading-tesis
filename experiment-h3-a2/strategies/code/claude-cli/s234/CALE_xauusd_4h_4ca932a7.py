import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_entry": (0, 4, "int"),
    "prev_ret_max": (-0.02, 0.02, "float"),
    "hold_bars": (2, 12, "int"),
    "stop_pct": (0.005, 0.05, "float"),
}


def _prev_day_return(df):
    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)
    day_first_close = df["close"].groupby(day_series).transform("first")
    day_last_close = df["close"].groupby(day_series).transform("last")
    day_ret = day_last_close / day_first_close - 1.0

    unique_days = pd.Series(pd.Index(day).unique())
    day_ret_by_day = day_ret.groupby(day_series).first()
    day_ret_by_day = day_ret_by_day.reindex(unique_days)

    prev_day_ret_by_day = day_ret_by_day.shift(1)
    prev_ret_for_bar = day_series.map(prev_day_ret_by_day)
    return prev_ret_for_bar


def indicators(df, dow_entry, prev_ret_max, hold_bars, stop_pct):
    out = pd.DataFrame(index=df.index)

    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)

    out["dow"] = df.index.dayofweek.astype(float)
    out["is_first_bar_of_day"] = (day_series != day_series.shift(1)).astype(float)
    out["is_first_bar_of_day"].iloc[0] = 1.0

    out["prev_day_return"] = _prev_day_return(df)

    out["is_target_dow"] = (out["dow"] == float(dow_entry)).astype(float)
    out["entry_candidate"] = (
        (out["is_target_dow"] > 0.5)
        & (out["is_first_bar_of_day"] > 0.5)
        & (out["prev_day_return"] <= prev_ret_max)
    ).astype(float)

    return out


def generate_signals(df, dow_entry, prev_ret_max, hold_bars, stop_pct):
    ind = indicators(df, dow_entry, prev_ret_max, hold_bars, stop_pct)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_candidate = ind["entry_candidate"].to_numpy() > 0.5
    close = df["close"].to_numpy(dtype=float)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_candidate[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
        else:
            bars_held = i - entry_idx
            floating_ret = (close[i] / entry_price) - 1.0

            hit_time_exit = bars_held >= hold_bars
            hit_stop = floating_ret <= -stop_pct

            if hit_time_exit or hit_stop:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits