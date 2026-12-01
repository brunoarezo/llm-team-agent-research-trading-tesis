import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "tick_mult": (1.0, 3.0, "float"),
    "trend_n": (10, 100, "int"),
    "hold_max": (5, 50, "int"),
}


def indicators(df, lookback, tick_mult, trend_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    min_prev = low.shift(1).rolling(window=lookback, min_periods=lookback).min()
    vol_mean_prev = volume.shift(1).rolling(window=lookback, min_periods=lookback).mean()
    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    vol_ratio = volume / vol_mean_prev
    dist_to_trend = close - trend_ma

    sweep_raw = (low < min_prev) & (close > min_prev)
    vol_confirm = volume > (tick_mult * vol_mean_prev)
    below_trend = close < trend_ma

    signal = sweep_raw & vol_confirm & below_trend

    out = pd.DataFrame(index=df.index)
    out["min_prev"] = min_prev
    out["vol_mean_prev"] = vol_mean_prev
    out["vol_ratio"] = vol_ratio
    out["trend_ma"] = trend_ma
    out["dist_to_trend"] = dist_to_trend
    out["sweep_raw"] = sweep_raw.astype(float)
    out["vol_confirm"] = vol_confirm.astype(float)
    out["below_trend"] = below_trend.astype(float)
    out["signal"] = signal.astype(float)
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, lookback, tick_mult, trend_n, hold_max):
    ind = indicators(df, lookback, tick_mult, trend_n, hold_max)
    signal_vals = ind["signal"].astype(bool).values

    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    sweep_high = np.nan
    sweep_low = np.nan
    bars_held = 0

    for t in range(n):
        if not in_position and t > 0 and signal_vals[t - 1]:
            entries_arr[t] = True
            in_position = True
            sweep_high = high[t - 1]
            sweep_low = low[t - 1]
            bars_held = 0
            continue

        if in_position:
            bars_held += 1
            hit_target = close[t] > sweep_high
            hit_stop = close[t] < sweep_low
            hit_time = bars_held >= hold_max
            if hit_target or hit_stop or hit_time:
                exits_arr[t] = True
                in_position = False
                sweep_high = np.nan
                sweep_low = np.nan
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits