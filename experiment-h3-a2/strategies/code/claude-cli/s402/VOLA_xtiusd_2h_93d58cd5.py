import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 80, "int"),
    "range_z": (1.0, 3.5, "float"),
    "max_hold": (2, 15, "int"),
}


def indicators(df, vol_window, range_z, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    bar_range = high - low

    range_mean = bar_range.rolling(vol_window, min_periods=vol_window).mean()
    range_std = bar_range.rolling(vol_window, min_periods=vol_window).std()

    range_z_score = (bar_range - range_mean) / range_std.replace(0, np.nan)

    close_position = (close - low) / bar_range.replace(0, np.nan)

    bar_return = close - open_

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["range_mean"] = range_mean
    out["range_std"] = range_std
    out["range_z_score"] = range_z_score
    out["close_position"] = close_position
    out["bar_return"] = bar_return
    return out


def generate_signals(df, vol_window, range_z, max_hold):
    ind = indicators(df, vol_window, range_z, max_hold)

    bar_range = ind["bar_range"]
    range_mean = ind["range_mean"]
    range_z_score = ind["range_z_score"]
    close_position = ind["close_position"]
    bar_return = ind["bar_return"]

    entries = (
        (range_z_score > range_z)
        & (close_position > 0.5)
        & (bar_return < 0)
    ).fillna(False)

    vol_normalized = (bar_range < range_mean).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    vol_norm_arr = vol_normalized.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if vol_norm_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits