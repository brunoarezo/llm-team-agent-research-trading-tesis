import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras": (3, 15, "int"),
    "act_mult": (1.2, 3.0, "float"),
    "desp_max": (0.2, 1.5, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, n_barras, act_mult, desp_max, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    vol_sum_n = volume.rolling(n_barras).sum()
    vol_median_100 = volume.rolling(100).median()
    vol_baseline_n = vol_median_100 * n_barras

    activity_ratio = vol_sum_n / vol_baseline_n

    prev_close_close = close.shift(n_barras)
    displacement = (close / prev_close_close - 1.0).abs()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean()

    displacement_price = (close - prev_close_close).abs()
    displacement_threshold = desp_max * atr20

    rolling_low_n = low.rolling(n_barras).min()

    out = pd.DataFrame(index=df.index)
    out["vol_sum_n"] = vol_sum_n
    out["vol_baseline_n"] = vol_baseline_n
    out["activity_ratio"] = activity_ratio
    out["displacement_price"] = displacement_price
    out["displacement_pct"] = displacement
    out["atr20"] = atr20
    out["displacement_threshold"] = displacement_threshold
    out["rolling_low_n"] = rolling_low_n

    return out


def generate_signals(df, n_barras, act_mult, desp_max, hold_bars):
    ind = indicators(df, n_barras, act_mult, desp_max, hold_bars)
    close = df["close"]

    valid = ind["vol_baseline_n"].notna() & ind["atr20"].notna() & ind["displacement_price"].notna()

    activity_ok = ind["activity_ratio"] > act_mult
    displacement_ok = ind["displacement_price"] < ind["displacement_threshold"]

    entries_raw = valid & activity_ok & displacement_ok

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    stop_level = np.nan

    entries_raw_vals = entries_raw.values
    close_vals = close.values
    low_n_vals = ind["rolling_low_n"].values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_position += 1
            stop_hit = close_vals[i] < stop_level
            time_hit = bars_in_position >= hold_bars
            if stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
                stop_level = np.nan
            continue

        if entries_raw_vals[i]:
            entries_arr[i] = True
            in_position = True
            bars_in_position = 0
            stop_level = low_n_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits