import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "k": (1.0, 3.5, "float"),
    "pct_bajo": (0.05, 0.4, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_max": (3, 48, "int"),
}


def indicators(df, vol_n, k, pct_bajo, vol_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))
    rolling_std = log_ret.shift(1).rolling(vol_n, min_periods=vol_n).std()

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    vol_median = volume.shift(1).rolling(vol_n, min_periods=vol_n).median()
    vol_ratio = volume / vol_median

    threshold_ret = -k * rolling_std

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rolling_std"] = rolling_std
    out["threshold_ret"] = threshold_ret
    out["close_pos_in_range"] = close_pos_in_range
    out["vol_ratio"] = vol_ratio
    out["atr14"] = atr14
    return out


def generate_signals(df, vol_n, k, pct_bajo, vol_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, vol_n, k, pct_bajo, vol_mult, hold_max)

    cascade_bar = (
        (ind["log_ret"] < ind["threshold_ret"])
        & (ind["close_pos_in_range"] <= pct_bajo)
        & (ind["vol_ratio"] > vol_mult)
    )
    cascade_bar = cascade_bar.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan
    entry_atr = np.nan
    bars_held = 0

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    cascade_vals = cascade_bar.values
    atr_vals = ind["atr14"].values

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_level = entry_low - 2.0 * entry_atr if not math.isnan(entry_atr) else np.nan
            target_hit = close_vals[i] > entry_high
            stop_hit = (not math.isnan(stop_level)) and (close_vals[i] < stop_level)
            time_hit = bars_held >= hold_max

            if target_hit or stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                entry_low = np.nan
                entry_atr = np.nan
                bars_held = 0
        else:
            if cascade_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high = high_vals[i]
                entry_low = low_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0

    return entries, exits