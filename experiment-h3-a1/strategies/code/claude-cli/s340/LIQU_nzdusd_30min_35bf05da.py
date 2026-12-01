import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (10, 60, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "tercio": (0.15, 0.45, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, vol_lookback, k_sigma, tercio, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    ret = close / open_ - 1.0
    sigma = ret.rolling(vol_lookback, min_periods=vol_lookback).std()

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    threshold = -k_sigma * sigma
    midpoint = low + 0.5 * (high - low)
    lower_third_level = low + tercio * (high - low)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["threshold"] = threshold
    out["close_pos"] = close_pos
    out["midpoint"] = midpoint
    out["lower_third_level"] = lower_third_level
    return out


def generate_signals(df, vol_lookback, k_sigma, tercio, hold_max):
    ind = indicators(df, vol_lookback, k_sigma, tercio, hold_max)

    close = df["close"]

    signal_bar = (ind["ret"] < ind["threshold"]) & (close < ind["lower_third_level"])
    signal_bar = signal_bar.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_level = np.nan

    idx = df.index
    n = len(idx)

    for i in range(n):
        if not in_position:
            if signal_bar.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                target_level = ind["midpoint"].iloc[i]
        else:
            bars_held = i - entry_idx
            reached_target = (
                not np.isnan(target_level) and close.iloc[i] > target_level
            )
            timed_out = bars_held >= hold_max
            if reached_target or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan

    return entries, exits