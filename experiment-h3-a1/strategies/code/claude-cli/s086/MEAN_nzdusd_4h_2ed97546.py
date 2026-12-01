import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N_lookback": (5, 30, "int"),
    "close_pos": (0.15, 0.45, "float"),
    "vol_ratio": (0.6, 1.1, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, N_lookback, close_pos, vol_ratio, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close_min = close.shift(1).rolling(window=N_lookback, min_periods=N_lookback).min()

    rng = (high - low).replace(0, np.nan)
    close_position_in_range = (close - low) / rng

    vol_avg_prev = volume.shift(1).rolling(window=N_lookback, min_periods=N_lookback).mean()

    sma_close = close.rolling(window=N_lookback, min_periods=N_lookback).mean()

    out = pd.DataFrame(index=df.index)
    out["prev_close_min"] = prev_close_min
    out["close_position_in_range"] = close_position_in_range
    out["vol_avg_prev"] = vol_avg_prev
    out["sma_close"] = sma_close
    out["volume"] = volume
    out["close"] = close

    return out


def generate_signals(df, N_lookback, close_pos, vol_ratio, hold_max):
    ind = indicators(df, N_lookback, close_pos, vol_ratio, hold_max)

    cond_close_below_prev_min = ind["close"] < ind["prev_close_min"]
    cond_close_in_lower_quartile = ind["close_position_in_range"] < close_pos
    cond_volume_decreasing = ind["volume"] < (ind["vol_avg_prev"] * vol_ratio)

    entries_raw = cond_close_below_prev_min & cond_close_in_lower_quartile & cond_volume_decreasing
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0
    sma = ind["sma_close"]
    close = ind["close"]

    for i in range(n):
        if not in_position:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            exit_by_sma = (not pd.isna(sma.iloc[i])) and (close.iloc[i] > sma.iloc[i])
            exit_by_time = bars_since_entry >= hold_max
            if exit_by_sma or exit_by_time:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0

    return entries, exits