import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "k": (1.0, 3.5, "float"),
    "k_stop": (2.5, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n, k, k_stop, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=n, min_periods=n).mean()
    ma = close.rolling(window=n, min_periods=n).mean()

    lower_band = ma - k * atr
    stop_band = ma - k_stop * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ma"] = ma
    out["lower_band"] = lower_band
    out["stop_band"] = stop_band
    out["dist_to_ma"] = close - ma
    return out


def generate_signals(df, n, k, k_stop, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, n, k, k_stop, hold_max)
    ma = ind["ma"]
    lower_band = ind["lower_band"]
    stop_band = ind["stop_band"]

    turn_bar = close > open_
    overextended = close < lower_band

    raw_entry = overextended & turn_bar & ma.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    idx = df.index
    close_vals = close.values
    ma_vals = ma.values
    stop_vals = stop_band.values
    raw_entry_vals = raw_entry.values

    for i in range(len(idx)):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            back_to_mean = not np.isnan(ma_vals[i]) and close_vals[i] >= ma_vals[i]
            further_extension = not np.isnan(stop_vals[i]) and close_vals[i] < stop_vals[i]
            time_stop = bars_held >= hold_max

            if back_to_mean or further_extension or time_stop:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits