import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_n": (20, 120, "int"),
    "range_mult": (1.3, 2.5, "float"),
    "ret_n": (2, 10, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, range_n, range_mult, ret_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    median_range = bar_range.rolling(range_n, min_periods=range_n).median()

    range_threshold = median_range * range_mult
    is_exceptional_range = bar_range > range_threshold

    mid_point = low + 0.5 * (high - low)
    close_upper_half = close > mid_point

    bar_return = close - close.shift(1)
    close_below_lookback = close < close.shift(ret_n)
    prior_weakness = (bar_return < 0) | close_below_lookback

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["median_range"] = median_range
    out["range_threshold"] = range_threshold
    out["is_exceptional_range"] = is_exceptional_range.astype(float)
    out["mid_point"] = mid_point
    out["close_upper_half"] = close_upper_half.astype(float)
    out["bar_return"] = bar_return
    out["prior_weakness"] = prior_weakness.astype(float)

    return out


def generate_signals(df, range_n, range_mult, ret_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, range_n, range_mult, ret_n, hold_bars)

    setup = (
        (ind["is_exceptional_range"] > 0)
        & (ind["close_upper_half"] > 0)
        & (ind["prior_weakness"] > 0)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan

    setup_vals = setup.values
    high_vals = high.values
    low_vals = low.values
    close_vals = close.values

    for i in range(n):
        if not in_position:
            if setup_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high = high_vals[i]
                entry_low = low_vals[i]
        else:
            bars_held = i - entry_idx
            time_exit = bars_held >= hold_bars
            profit_exit = close_vals[i] > entry_high
            stop_exit = close_vals[i] < entry_low

            if time_exit or profit_exit or stop_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                entry_low = np.nan

    return entries, exits