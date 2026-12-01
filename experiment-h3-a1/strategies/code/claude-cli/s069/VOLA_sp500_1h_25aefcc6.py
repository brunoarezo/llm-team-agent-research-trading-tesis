import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rv_window": (5, 30, "int"),
    "rv_lookback": (40, 200, "int"),
    "rv_percentile": (0.70, 0.95, "float"),
    "close_pos_thresh": (0.20, 0.45, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, rv_window, rv_lookback, rv_percentile, close_pos_thresh, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))

    rv = log_ret.rolling(window=rv_window, min_periods=rv_window).std()

    rv_threshold = rv.rolling(window=rv_lookback, min_periods=rv_lookback).quantile(rv_percentile)
    rv_median = rv.rolling(window=rv_lookback, min_periods=rv_lookback).median()

    bar_range = high - low
    safe_range = bar_range.replace(0, np.nan)
    close_pos = (close - low) / safe_range
    close_pos = close_pos.fillna(0.5)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv"] = rv
    out["rv_threshold"] = rv_threshold
    out["rv_median"] = rv_median
    out["close_pos"] = close_pos
    return out


def generate_signals(df, rv_window, rv_lookback, rv_percentile, close_pos_thresh, hold_max):
    ind = indicators(df, rv_window, rv_lookback, rv_percentile, close_pos_thresh, hold_max)

    rv = ind["rv"]
    rv_threshold = ind["rv_threshold"]
    rv_median = ind["rv_median"]
    close_pos = ind["close_pos"]

    valid = rv.notna() & rv_threshold.notna() & rv_median.notna()

    entries = valid & (rv > rv_threshold) & (close_pos < close_pos_thresh)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_arr = entries.to_numpy()
    rv_arr = rv.to_numpy()
    rv_median_arr = rv_median.to_numpy()
    exit_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            normalized = (not np.isnan(rv_arr[i])) and (not np.isnan(rv_median_arr[i])) and (rv_arr[i] < rv_median_arr[i])
            if normalized or bars_held >= hold_max:
                exit_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits