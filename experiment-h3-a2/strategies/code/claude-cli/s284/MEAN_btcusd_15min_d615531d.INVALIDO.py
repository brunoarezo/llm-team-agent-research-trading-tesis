import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_n": (4, 20, "int"),
    "vol_n": (20, 120, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "trend_n": (100, 400, "int"),
    "stop_n": (3, 20, "int"),
}


def indicators(df, drop_n, vol_n, k_sigma, trend_n, stop_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_close = np.log(close)
    ret1 = log_close.diff()

    r_n = log_close - log_close.shift(drop_n)

    sigma = ret1.rolling(vol_n, min_periods=vol_n).std()

    drop_threshold = -k_sigma * sigma * math.sqrt(drop_n)

    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    stop_low = low.rolling(stop_n, min_periods=stop_n).min()

    out = pd.DataFrame(index=df.index)
    out["r_n"] = r_n
    out["sigma"] = sigma
    out["drop_threshold"] = drop_threshold
    out["trend_ma"] = trend_ma
    out["close_pos_in_range"] = close_pos_in_range
    out["stop_low"] = stop_low
    out["entry_ref_close"] = close.shift(drop_n)
    return out


def generate_signals(df, drop_n, vol_n, k_sigma, trend_n, stop_n):
    close = df["close"]
    ind = indicators(df, drop_n, vol_n, k_sigma, trend_n, stop_n)

    extreme_drop = ind["r_n"] <= ind["drop_threshold"]
    above_trend = close > ind["trend_ma"]
    upper_close = ind["close_pos_in_range"] >= 0.5

    entries = extreme_drop & above_trend & upper_close
    entries = entries.fillna(False)

    hold_max = drop_n * 4

    n = len(df)
    close_vals = close.values
    entry_ref_vals = ind["entry_ref_close"].values
    stop_low_vals = ind["stop_low"].values
    entries_vals = entries.values

    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    fill_target = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            hit_target = (not np.isnan(fill_target)) and (close_vals[i] >= fill_target)
            hit_stop = (not np.isnan(stop_level)) and (close_vals[i] < stop_level)
            hit_time = bars_in_pos >= hold_max

            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
                fill_target = np.nan
                stop_level = np.nan
                if entries_vals[i]:
                    in_position = True
                    bars_in_pos = 0
                    fill_target = entry_ref_vals[i]
                    stop_level = stop_low_vals[i]
        else:
            if entries_vals[i]:
                in_position = True
                bars_in_pos = 0
                fill_target = entry_ref_vals[i]
                stop_level = stop_low_vals[i]

    exits_series = pd.Series(exits, index=df.index)
    return entries, exits_series