import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_period": (150, 400, "int"),
    "rsi_period": (2, 14, "int"),
    "rsi_low": (15, 35, "float"),
    "rsi_exit": (45, 70, "float"),
    "hold_max": (20, 100, "int"),
}


def _rsi(close, period):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(avg_gain != 0.0, 0.0)
    return rsi


def indicators(df, trend_period, rsi_period, rsi_low, rsi_exit, hold_max):
    close = df["close"]
    sma_trend = close.rolling(window=trend_period, min_periods=trend_period).mean()
    rsi = _rsi(close, rsi_period)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["rsi"] = rsi
    out["above_trend"] = close > sma_trend
    return out


def generate_signals(df, trend_period, rsi_period, rsi_low, rsi_exit, hold_max):
    close = df["close"]
    sma_trend = close.rolling(window=trend_period, min_periods=trend_period).mean()
    rsi = _rsi(close, rsi_period)

    above_trend = close > sma_trend
    pullback = rsi < rsi_low

    entries = (above_trend & pullback).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    rsi_arr = rsi.to_numpy()
    above_arr = above_trend.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            rsi_val = rsi_arr[i]
            above_val = above_arr[i]
            rsi_exit_cond = (not np.isnan(rsi_val)) and rsi_val > rsi_exit
            trend_exit_cond = (not above_val) if not np.isnan(above_val) else False
            hold_exit_cond = bars_held >= hold_max

            if rsi_exit_cond or trend_exit_cond or hold_exit_cond:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits