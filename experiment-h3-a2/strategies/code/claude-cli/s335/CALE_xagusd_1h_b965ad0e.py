import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 1, "int"),
    "entry_hour": (0, 23, "int"),
    "hold_bars": (3, 48, "int"),
    "lookback": (3, 30, "int"),
    "vol_median_window": (20, 200, "int"),
}


def indicators(df, entry_dow, entry_hour, hold_bars, lookback, vol_median_window):
    dow = df.index.dayofweek.to_series(index=df.index)
    hour = df.index.hour.to_series(index=df.index)

    lookback_return = df["close"].pct_change(lookback)

    lookback_low = df["low"].rolling(lookback).min().shift(1)

    vol_median = df["volume"].rolling(vol_median_window).median()

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["hour"] = hour
    out["lookback_return"] = lookback_return
    out["lookback_low"] = lookback_low
    out["vol_median"] = vol_median
    out["volume"] = df["volume"]
    return out


def generate_signals(df, entry_dow, entry_hour, hold_bars, lookback, vol_median_window):
    ind = indicators(df, entry_dow, entry_hour, hold_bars, lookback, vol_median_window)

    is_slot = (ind["dow"] == entry_dow) & (ind["hour"] == entry_hour)
    not_chasing = ind["lookback_return"] <= 0
    active_volume = ind["volume"] > ind["vol_median"]

    entries = is_slot & not_chasing & active_volume
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)
    close = df["close"].to_numpy()
    lookback_low_arr = ind["lookback_low"].to_numpy()

    for i in entry_idx:
        stop_level = lookback_low_arr[i]
        exit_i = None
        j_end = min(i + hold_bars, n - 1)
        if not np.isnan(stop_level):
            for j in range(i + 1, j_end + 1):
                if close[j] < stop_level:
                    exit_i = j
                    break
        if exit_i is None:
            exit_i = j_end
        if exit_i > i:
            exits.iloc[exit_i] = True

    return entries, exits