import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (5, 30, "int"),
    "pct_window": (100, 500, "int"),
    "pct_threshold": (0.6, 0.95, "float"),
    "hold_bars": (3, 24, "int"),
}


def indicators(df, vol_window, pct_window, pct_threshold, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    realized_vol = ret.rolling(vol_window).std()

    vol_percentile = realized_vol.rolling(pct_window).quantile(pct_threshold)
    vol_median = realized_vol.rolling(pct_window).median()

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    out["vol_median"] = vol_median
    out["close_position"] = close_position
    out["close_up"] = close > close.shift(1)
    return out


def generate_signals(df, vol_window, pct_window, pct_threshold, hold_bars):
    ind = indicators(df, vol_window, pct_window, pct_threshold, hold_bars)

    high_vol = ind["realized_vol"] > ind["vol_percentile"]
    close_up = ind["close_up"]
    upper_third = ind["close_position"] >= (2.0 / 3.0)

    entry_raw = (high_vol & close_up & upper_third).fillna(False)

    vol_normalized = (ind["realized_vol"] < ind["vol_median"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = entry_raw.values
    norm_vals = vol_normalized.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if norm_vals[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits