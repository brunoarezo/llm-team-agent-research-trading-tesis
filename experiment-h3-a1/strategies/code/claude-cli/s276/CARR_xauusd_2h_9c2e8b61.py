import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_largo": (60, 220, "int"),
    "slope_frac": (0.3, 0.7, "float"),
    "vol_n": (30, 120, "int"),
    "q_vol": (0.15, 0.45, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, ma_largo, slope_frac, vol_n, q_vol, hold_max):
    close = df["close"]
    volume = df["volume"]

    sma_largo = close.rolling(window=ma_largo, min_periods=ma_largo).mean()

    lag = max(1, int(round(ma_largo * slope_frac / 2)))
    sma_lag = sma_largo.shift(lag)
    slope = sma_largo - sma_lag

    vol_threshold = volume.rolling(window=vol_n, min_periods=vol_n).quantile(q_vol)

    anchor_up = (close > sma_largo) & (slope > 0)
    depressed_activity = volume < vol_threshold
    bullish_bar = close >= df["open"]

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_largo_lag"] = sma_lag
    out["slope"] = slope
    out["vol_threshold"] = vol_threshold
    out["anchor_up"] = anchor_up.astype(float)
    out["depressed_activity"] = depressed_activity.astype(float)
    out["bullish_bar"] = bullish_bar.astype(float)

    return out


def generate_signals(df, ma_largo, slope_frac, vol_n, q_vol, hold_max):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    sma_largo = close.rolling(window=ma_largo, min_periods=ma_largo).mean()

    lag = max(1, int(round(ma_largo * slope_frac / 2)))
    sma_lag = sma_largo.shift(lag)
    slope = sma_largo - sma_lag

    vol_threshold = volume.rolling(window=vol_n, min_periods=vol_n).quantile(q_vol)

    anchor_up = (close > sma_largo) & (slope > 0)
    depressed_activity = volume < vol_threshold
    bullish_bar = close >= open_

    raw_entry = anchor_up & depressed_activity & bullish_bar
    raw_entry = raw_entry.fillna(False)

    lost_anchor = (close < sma_largo).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    close_vals = close.values
    sma_vals = sma_largo.values
    raw_entry_vals = raw_entry.values
    lost_anchor_vals = lost_anchor.values

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            exit_signal = lost_anchor_vals[i] or bars_in_position >= hold_max
            if exit_signal:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits