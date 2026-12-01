import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (4, 40, "int"),
    "ret_thr": (0.005, 0.06, "float"),
    "vol_frac": (0.4, 1.1, "float"),
    "hold_bars": (4, 60, "int"),
    "stop_frac": (0.02, 0.15, "float"),
}


def indicators(df, lookback, ret_thr, vol_frac, hold_bars, stop_frac):
    close = df["close"]
    volume = df["volume"]

    past_ret = close / close.shift(lookback) - 1.0

    vol_ma = volume.rolling(96, min_periods=1).mean().shift(1)
    vol_ratio = volume / vol_ma

    dow = df.index.dayofweek
    is_weekend = pd.Series((dow >= 5).astype(int), index=df.index)
    is_monday = pd.Series((dow == 0).astype(int), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["past_ret"] = past_ret
    out["vol_ratio"] = vol_ratio
    out["is_weekend"] = is_weekend
    out["is_monday"] = is_monday
    return out


def generate_signals(df, lookback, ret_thr, vol_frac, hold_bars, stop_frac):
    close = df["close"]
    ind = indicators(df, lookback, ret_thr, vol_frac, hold_bars, stop_frac)

    is_weekend = ind["is_weekend"] == 1
    is_monday = ind["is_monday"] == 1
    weak_prior = ind["past_ret"] < -ret_thr
    depressed_vol = ind["vol_ratio"] < vol_frac

    raw_entry = is_weekend & weak_prior & depressed_vol
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_price = np.nan
    bars_in_pos = 0
    monday_bars = 0

    close_vals = close.values
    raw_entry_vals = raw_entry.values
    is_monday_vals = is_monday.values

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if is_monday_vals[i]:
                monday_bars += 1
            else:
                monday_bars = 0

            price = close_vals[i]
            hit_stop = price <= entry_price * (1.0 - stop_frac)
            hit_hold = bars_in_pos >= hold_bars
            hit_monday_reopen = is_monday_vals[i] and monday_bars >= 4

            if hit_stop or hit_hold or hit_monday_reopen:
                exits_vals[i] = True
                in_pos = False
                entry_price = np.nan
                bars_in_pos = 0
                monday_bars = 0
        else:
            if raw_entry_vals[i]:
                entries_vals[i] = True
                in_pos = True
                entry_price = close_vals[i]
                bars_in_pos = 0
                monday_bars = 0

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits