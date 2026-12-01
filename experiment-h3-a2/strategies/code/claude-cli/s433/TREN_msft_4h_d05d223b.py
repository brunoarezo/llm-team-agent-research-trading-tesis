import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "range_lookback": (15, 70, "int"),
    "close_pos_threshold": (0.6, 0.95, "float"),
    "activity_lookback": (20, 90, "int"),
    "activity_max_ratio": (0.7, 1.5, "float"),
    "exit_mid": (0.3, 0.65, "float"),
}


def indicators(df, range_lookback, close_pos_threshold, activity_lookback, activity_max_ratio, exit_mid):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    roll_max = high.rolling(range_lookback, min_periods=range_lookback).max()
    roll_min = low.rolling(range_lookback, min_periods=range_lookback).min()
    range_span = roll_max - roll_min

    close_pos = (close - roll_min) / range_span.replace(0, np.nan)

    recent_vol_avg = volume.rolling(3, min_periods=3).mean()
    vol_median = volume.rolling(activity_lookback, min_periods=activity_lookback).median()
    activity_ratio = recent_vol_avg / vol_median.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["roll_max"] = roll_max
    out["roll_min"] = roll_min
    out["range_span"] = range_span
    out["close_pos"] = close_pos
    out["recent_vol_avg"] = recent_vol_avg
    out["vol_median"] = vol_median
    out["activity_ratio"] = activity_ratio
    return out


def generate_signals(df, range_lookback, close_pos_threshold, activity_lookback, activity_max_ratio, exit_mid):
    ind = indicators(df, range_lookback, close_pos_threshold, activity_lookback, activity_max_ratio, exit_mid)

    close_pos = ind["close_pos"]
    activity_ratio = ind["activity_ratio"]

    valid = close_pos.notna() & activity_ratio.notna()

    entries = valid & (close_pos >= close_pos_threshold) & (activity_ratio <= activity_max_ratio)
    exits = valid & ((close_pos < exit_mid) | (activity_ratio > (2.0 * activity_max_ratio)))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits