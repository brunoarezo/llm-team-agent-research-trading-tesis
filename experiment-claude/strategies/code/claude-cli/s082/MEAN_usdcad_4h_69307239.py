import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_bars": (20, 90, "int"),
    "k_entry": (1.0, 3.5, "float"),
    "k_stop": (1.0, 3.5, "float"),
    "hold_max": (5, 40, "int"),
    "accel_lookback": (2, 8, "int"),
}


def indicators(df, ma_bars, k_entry, k_stop, hold_max, accel_lookback):
    close = df["close"]

    ma = close.rolling(window=ma_bars, min_periods=ma_bars).mean()
    std = close.rolling(window=ma_bars, min_periods=ma_bars).std()

    lower_band = ma - k_entry * std
    upper_recover = ma

    recent_low = close.rolling(window=accel_lookback, min_periods=accel_lookback).min()
    decel = close > recent_low

    zscore = (close - ma) / std.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["lower_band"] = lower_band
    out["upper_recover"] = upper_recover
    out["recent_low"] = recent_low
    out["decel"] = decel
    out["zscore"] = zscore
    return out


def generate_signals(df, ma_bars, k_entry, k_stop, hold_max, accel_lookback):
    close = df["close"]
    ind = indicators(df, ma_bars, k_entry, k_stop, hold_max, accel_lookback)

    ma = ind["ma"]
    std = ind["std"]
    lower_band = ind["lower_band"]
    decel = ind["decel"]

    valid = ma.notna() & std.notna() & (std > 0)

    raw_entry = valid & (close < lower_band) & decel

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_std = np.nan
    bars_in_pos = 0

    close_vals = close.values
    ma_vals = ma.values
    std_vals = std.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_std = std_vals[i]
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            price = close_vals[i]
            ma_now = ma_vals[i]

            recovered = (not np.isnan(ma_now)) and (price >= ma_now)
            stopped = (not np.isnan(entry_std)) and (price < entry_price - k_stop * entry_std)
            timed_out = bars_in_pos >= hold_max

            if recovered or stopped or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_std = np.nan
                bars_in_pos = 0

    return entries, exits