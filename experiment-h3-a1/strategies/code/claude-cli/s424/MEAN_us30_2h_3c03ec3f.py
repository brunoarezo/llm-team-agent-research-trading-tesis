import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_n": (3, 12, "int"),
    "drop_k": (1.0, 2.5, "float"),
    "vol_ratio": (0.5, 1.0, "float"),
    "exit_ma": (10, 60, "int"),
    "max_hold": (6, 24, "int"),
}


def indicators(df, drop_n, drop_k, vol_ratio, exit_ma, max_hold):
    close = df["close"]
    volume = df["volume"]

    ret_n = close.pct_change(drop_n)

    ret_1 = close.pct_change()
    std_n_series = ret_1.rolling(drop_n).std()
    std_n_ref = std_n_series.rolling(100).mean()

    vol_mean_n = volume.rolling(drop_n).mean()
    vol_mean_100 = volume.rolling(100).mean()
    vol_rel = vol_mean_n / vol_mean_100

    roll_min_n = close.rolling(drop_n).min()

    exit_ma_series = close.rolling(exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["std_n_ref"] = std_n_ref
    out["vol_rel"] = vol_rel
    out["roll_min_n"] = roll_min_n
    out["exit_ma"] = exit_ma_series
    out["close"] = close

    return out


def generate_signals(df, drop_n, drop_k, vol_ratio, exit_ma, max_hold):
    ind = indicators(df, drop_n, drop_k, vol_ratio, exit_ma, max_hold)

    close = df["close"]

    abnormal_drop = ind["ret_n"] < -drop_k * ind["std_n_ref"]
    low_activity = ind["vol_rel"] < vol_ratio
    above_min = close > ind["roll_min_n"]

    entries_raw = abnormal_drop & low_activity & above_min
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    stop_level = np.nan

    entries_arr = entries_raw.values
    close_arr = close.values
    exit_ma_arr = ind["exit_ma"].values
    roll_min_arr = ind["roll_min_n"].values

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                stop_level = roll_min_arr[i]
        else:
            held = i - entry_idx
            reverted = (not math.isnan(exit_ma_arr[i])) and close_arr[i] >= exit_ma_arr[i]
            stopped = (not math.isnan(stop_level)) and close_arr[i] < stop_level
            timed_out = held >= max_hold

            if reverted or stopped or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                stop_level = np.nan

    return entries, exits