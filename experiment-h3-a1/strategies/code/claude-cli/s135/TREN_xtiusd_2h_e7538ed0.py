import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "k_band": (0.5, 3.0, "float"),
    "slope_n": (5, 40, "int"),
    "max_hold": (5, 40, "int"),
}


def indicators(df, ma_n, k_band, slope_n, max_hold):
    close = df["close"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    std = close.rolling(window=ma_n, min_periods=ma_n).std()
    lower_band = ma - k_band * std

    ma_ref = ma.shift(slope_n)
    ma_slope = ma - ma_ref

    dist_to_band = close - lower_band

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["lower_band"] = lower_band
    out["ma_ref"] = ma_ref
    out["ma_slope"] = ma_slope
    out["dist_to_band"] = dist_to_band

    return out


def generate_signals(df, ma_n, k_band, slope_n, max_hold):
    close = df["close"]
    ind = indicators(df, ma_n, k_band, slope_n, max_hold)

    ma = ind["ma"]
    lower_band = ind["lower_band"]
    ma_slope = ind["ma_slope"]

    uptrend = ma_slope > 0
    pullback = close < lower_band

    raw_entry = (pullback & uptrend).fillna(False).to_numpy()
    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            ma_i = ma_vals[i]
            recovered = (not np.isnan(ma_i)) and (close_vals[i] > ma_i)
            timed_out = bars_in_pos >= max_hold
            if recovered or timed_out:
                exits[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits