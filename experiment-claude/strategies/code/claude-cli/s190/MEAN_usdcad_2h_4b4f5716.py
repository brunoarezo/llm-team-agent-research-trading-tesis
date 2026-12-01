import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 50, "int"),
    "k": (1.0, 3.5, "float"),
    "v_mult": (1.0, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n, k, v_mult, hold_max):
    rolling_mean = df["close"].rolling(window=n, min_periods=n).mean()
    rolling_std = df["close"].rolling(window=n, min_periods=n).std()
    lower_band = rolling_mean - k * rolling_std
    vol_mean = df["volume"].rolling(window=n, min_periods=n).mean()
    vol_ratio = df["volume"] / vol_mean

    out = pd.DataFrame(
        {
            "rolling_mean": rolling_mean,
            "rolling_std": rolling_std,
            "lower_band": lower_band,
            "vol_mean": vol_mean,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, k, v_mult, hold_max):
    ind = indicators(df, n, k, v_mult, hold_max)
    rolling_mean = ind["rolling_mean"]
    lower_band = ind["lower_band"]
    vol_ratio = ind["vol_ratio"]

    raw_entry = (df["close"] < lower_band) & (vol_ratio > v_mult)

    close_arr = df["close"].values
    mean_arr = rolling_mean.values
    raw_entry_arr = raw_entry.fillna(False).values

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(len(df)):
        if not in_position:
            if raw_entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            mean_i = mean_arr[i]
            exit_cond = (not np.isnan(mean_i) and close_arr[i] > mean_i) or (
                bars_in_position >= hold_max
            )
            if exit_cond:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits