import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "band_k": (1.0, 3.5, "float"),
    "slope_n": (3, 20, "int"),
    "flat_k": (0.05, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_n, band_k, slope_n, flat_k, hold_max):
    close = df["close"]

    ma = close.rolling(ma_n).mean()
    std = close.rolling(ma_n).std()

    lower_band = ma - band_k * std

    ma_shift = ma.shift(slope_n)
    slope = (ma - ma_shift) / std
    abs_slope = slope.abs()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["lower_band"] = lower_band
    out["slope"] = slope
    out["abs_slope"] = abs_slope
    return out


def generate_signals(df, ma_n, band_k, slope_n, flat_k, hold_max):
    close = df["close"]
    ind = indicators(df, ma_n, band_k, slope_n, flat_k, hold_max)

    ma = ind["ma"]
    lower_band = ind["lower_band"]
    abs_slope = ind["abs_slope"]

    valid = ma.notna() & lower_band.notna() & abs_slope.notna()

    raw_entry = (close < lower_band) & (abs_slope < flat_k) & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    close_vals = close.values
    ma_vals = ma.values
    raw_entry_vals = raw_entry.values

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            price_above_ma = (not np.isnan(ma_vals[i])) and (close_vals[i] > ma_vals[i])
            if price_above_ma or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits