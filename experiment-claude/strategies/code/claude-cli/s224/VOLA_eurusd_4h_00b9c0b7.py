import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_win": (3, 12, "int"),
    "vol_long": (30, 90, "int"),
    "vol_mult": (1.3, 3.0, "float"),
    "range_mult": (0.8, 2.0, "float"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, vol_win, vol_long, vol_mult, range_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_win).std()
    vol_median_long = realized_vol.rolling(vol_long).median()
    vol_spike_ratio = realized_vol / vol_median_long

    bar_range = high - low
    range_mean_long = bar_range.rolling(vol_long).mean()

    prev_bar_bearish = close.shift(1) < df["open"].shift(1)
    prev_range = bar_range.shift(1)
    prev_range_wide = prev_range > (range_mean_long.shift(1) * range_mult)

    close_upper_half = close > ((high + low) / 2)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_median_long"] = vol_median_long
    out["vol_spike_ratio"] = vol_spike_ratio
    out["bar_range"] = bar_range
    out["range_mean_long"] = range_mean_long
    out["prev_range"] = prev_range
    out["prev_range_wide"] = prev_range_wide.astype(float)
    out["prev_bar_bearish"] = prev_bar_bearish.astype(float)
    out["close_upper_half"] = close_upper_half.astype(float)

    return out


def generate_signals(df, vol_win, vol_long, vol_mult, range_mult, hold_max):
    ind = indicators(df, vol_win, vol_long, vol_mult, range_mult, hold_max)

    vol_spike = ind["vol_spike_ratio"] > vol_mult
    close_upper_half = ind["close_upper_half"] > 0.5
    prev_bearish_wide = (ind["prev_bar_bearish"] > 0.5) & (ind["prev_range_wide"] > 0.5)

    entries_raw = vol_spike & close_upper_half & prev_bearish_wide
    entries_raw = entries_raw.fillna(False)

    vol_normalized = ind["realized_vol"] < ind["vol_median_long"]
    vol_normalized = vol_normalized.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_arr = entries_raw.values
    vol_norm_arr = vol_normalized.values

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if vol_norm_arr[i] or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0

    return entries, exits