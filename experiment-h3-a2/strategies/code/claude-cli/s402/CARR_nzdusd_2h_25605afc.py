import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_window": (60, 240, "int"),
    "slope_lag": (5, 60, "int"),
    "pullback_window": (5, 25, "int"),
    "rsi_max": (30.0, 50.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, trend_window, slope_lag, pullback_window, rsi_max, hold_max):
    close = df["close"]

    sma_trend = close.rolling(trend_window, min_periods=trend_window).mean()
    sma_trend_lag = sma_trend.shift(slope_lag)
    trend_slope = sma_trend - sma_trend_lag

    sma_pullback = close.rolling(pullback_window, min_periods=pullback_window).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.rolling(pullback_window, min_periods=pullback_window).mean()
    avg_loss = loss.rolling(pullback_window, min_periods=pullback_window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.fillna(50.0)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_lag"] = sma_trend_lag
    out["trend_slope"] = trend_slope
    out["sma_pullback"] = sma_pullback
    out["rsi"] = rsi
    out["close_above_trend"] = (close > sma_trend).astype(float)
    out["close_below_pullback"] = (close < sma_pullback).astype(float)

    return out


def generate_signals(df, trend_window, slope_lag, pullback_window, rsi_max, hold_max):
    close = df["close"]
    ind = indicators(df, trend_window, slope_lag, pullback_window, rsi_max, hold_max)

    uptrend = (close > ind["sma_trend"]) & (ind["trend_slope"] > 0.0)
    pullback = (close < ind["sma_pullback"]) & (ind["rsi"] < rsi_max)

    valid = ind["sma_trend"].notna() & ind["sma_trend_lag"].notna() & ind["sma_pullback"].notna() & ind["rsi"].notna()

    entries = uptrend & pullback & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    close_vals = close.values
    sma_trend_vals = ind["sma_trend"].values
    sma_pullback_vals = ind["sma_pullback"].values
    entries_vals = entries.values

    exit_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            trend_broken = (not np.isnan(sma_trend_vals[i])) and (close_vals[i] < sma_trend_vals[i])
            recovered = (not np.isnan(sma_pullback_vals[i])) and (close_vals[i] > sma_pullback_vals[i])
            time_up = bars_held >= hold_max
            if trend_broken or recovered or time_up:
                exit_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_vals[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits