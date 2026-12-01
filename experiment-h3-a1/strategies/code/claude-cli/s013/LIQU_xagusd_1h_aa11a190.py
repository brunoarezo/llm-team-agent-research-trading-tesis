import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_lookback": (50, 150, "int"),
    "q_thresh": (1.2, 3.0, "float"),
    "vol_lookback": (50, 150, "int"),
    "v_thresh": (1.2, 2.6, "float"),
    "hold_bars": (2, 8, "int"),
}


def indicators(df, ret_lookback, q_thresh, vol_lookback, v_thresh, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(ret_lookback, min_periods=ret_lookback).std()
    z_ret = ret / ret_std.replace(0, np.nan)

    vol_median = volume.rolling(vol_lookback, min_periods=vol_lookback).median()
    vol_ratio = volume / vol_median.replace(0, np.nan)

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    capitulation = (ret < -q_thresh * ret_std) & (vol_ratio > v_thresh)

    prev_capitulation = capitulation.shift(1)
    prev_low = low.shift(1)
    prev_high = high.shift(1)

    no_continuation = low >= prev_low
    upper_third_close = close_pos >= (2.0 / 3.0)

    confirmed_reversal = prev_capitulation.fillna(False) & no_continuation & upper_third_close

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["z_ret"] = z_ret
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["capitulation"] = capitulation.astype(float)
    out["confirmed_reversal"] = confirmed_reversal.astype(float)
    out["prev_high_level"] = prev_high
    out["prev_low_level"] = prev_low
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, ret_lookback, q_thresh, vol_lookback, v_thresh, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, ret_lookback, q_thresh, vol_lookback, v_thresh, hold_bars)

    entries = ind["confirmed_reversal"].fillna(0).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    prev_high_arr = ind["prev_high_level"].to_numpy()
    prev_low_arr = ind["prev_low_level"].to_numpy()
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()

    for i in entry_idx:
        target_high = prev_high_arr[i]
        stop_low = prev_low_arr[i]
        exit_i = min(i + hold_bars, n - 1)

        for j in range(i + 1, n):
            hit_stop = (not np.isnan(stop_low)) and (close_arr[j] < stop_low)
            hit_target = (not np.isnan(target_high)) and (high_arr[j] >= target_high)
            if hit_stop or hit_target or j >= exit_i:
                exit_i = j
                break

        exits.iloc[exit_i] = True

    return entries, exits