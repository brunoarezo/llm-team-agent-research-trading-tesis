import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_n": (5, 30, "int"),
    "lookback_n": (20, 100, "int"),
    "exp_mult": (1.1, 3.0, "float"),
    "vol_mult": (1.1, 3.0, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, range_n, lookback_n, exp_mult, vol_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low

    prev_high_max = high.shift(1).rolling(range_n).max()
    prev_low_min = low.shift(1).rolling(range_n).min()
    prev_range_mean = bar_range.shift(1).rolling(range_n).mean()
    prev_vol_mean = volume.shift(1).rolling(range_n).mean()

    range_median_lookback = bar_range.shift(1).rolling(lookback_n).median()

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["prev_high_max"] = prev_high_max
    out["prev_low_min"] = prev_low_min
    out["prev_range_mean"] = prev_range_mean
    out["prev_vol_mean"] = prev_vol_mean
    out["range_median_lookback"] = range_median_lookback
    out["exp_threshold"] = prev_range_mean * exp_mult
    out["vol_threshold"] = prev_vol_mean * vol_mult
    out["is_contracted"] = prev_range_mean < range_median_lookback
    return out


def generate_signals(df, range_n, lookback_n, exp_mult, vol_mult, hold_bars):
    ind = indicators(df, range_n, lookback_n, exp_mult, vol_mult, hold_bars)
    close = df["close"]
    volume = df["volume"]

    breakout = close > ind["prev_high_max"]
    expansion = ind["bar_range"] > ind["exp_threshold"]
    vol_surge = volume > ind["vol_threshold"]
    contracted = ind["is_contracted"]

    valid = (
        ind["prev_high_max"].notna()
        & ind["prev_low_min"].notna()
        & ind["range_median_lookback"].notna()
    )

    entries = breakout & expansion & vol_surge & contracted & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    stop_level = ind["prev_low_min"].to_numpy()
    close_arr = close.to_numpy()

    in_position = False
    exit_target = -1
    stop_ref = np.nan

    exit_arr = np.zeros(n, dtype=bool)
    entry_arr = entries.to_numpy()

    for i in range(n):
        if not in_position and entry_arr[i]:
            in_position = True
            exit_target = min(i + hold_bars, n - 1)
            stop_ref = stop_level[i]
            continue
        if in_position:
            hit_stop = not np.isnan(stop_ref) and close_arr[i] < stop_ref
            hit_time = i >= exit_target
            if hit_stop or hit_time:
                exit_arr[i] = True
                in_position = False
                stop_ref = np.nan

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits