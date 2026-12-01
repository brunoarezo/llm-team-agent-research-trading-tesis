import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "drop_atr": (1.0, 3.5, "float"),
    "vol_mult": (1.0, 2.5, "float"),
    "max_hold": (4, 24, "int"),
}


def indicators(df, lookback, drop_atr, vol_mult, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(lookback).mean()

    sub_window = max(int(lookback // 4), 1)
    cum_ret = close / close.shift(sub_window) - 1.0

    roll_min = low.rolling(lookback).min()
    roll_max = high.rolling(lookback).max()
    range_width = (roll_max - roll_min).replace(0, np.nan)
    close_pos = (close - roll_min) / range_width

    vol_median = volume.rolling(lookback).median()
    vol_ratio = volume / vol_median.replace(0, np.nan)

    mid_range = (roll_max + roll_min) / 2.0

    drop_threshold = -drop_atr * atr / close.shift(sub_window)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["cum_ret"] = cum_ret
    out["drop_threshold"] = drop_threshold
    out["close_pos"] = close_pos
    out["vol_ratio"] = vol_ratio
    out["roll_min"] = roll_min
    out["roll_max"] = roll_max
    out["mid_range"] = mid_range

    return out


def generate_signals(df, lookback, drop_atr, vol_mult, max_hold):
    ind = indicators(df, lookback, drop_atr, vol_mult, max_hold)

    capitulation = (
        (ind["cum_ret"] < ind["drop_threshold"])
        & (ind["close_pos"] <= 0.10)
        & (ind["vol_ratio"] > vol_mult)
    )

    valid = (
        ind["atr"].notna()
        & ind["cum_ret"].notna()
        & ind["close_pos"].notna()
        & ind["vol_ratio"].notna()
        & ind["mid_range"].notna()
    )

    entries = (capitulation & valid).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"]
    mid_range = ind["mid_range"]

    in_position = False
    entry_idx = -1
    entry_mid = np.nan

    entries_arr = entries.values
    close_arr = close.values
    mid_arr = mid_range.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False
            if not np.isnan(entry_mid) and close_arr[i] > entry_mid:
                exit_now = True
            elif bars_held >= max_hold:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_mid = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_mid = mid_arr[i]

    return entries, exits