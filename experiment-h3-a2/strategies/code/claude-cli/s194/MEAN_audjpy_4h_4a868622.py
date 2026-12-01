import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "range_period": (10, 40, "int"),
    "percentile_threshold": (0.05, 0.30, "float"),
    "tick_short_period": (2, 10, "int"),
    "tick_contraction_mult": (0.5, 1.5, "float"),
    "trend_sma_period": (100, 300, "int"),
}

MAX_HOLDING_BARS = 12


def indicators(df, range_period, percentile_threshold, tick_short_period, tick_contraction_mult, trend_sma_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    roll_low = low.rolling(window=range_period, min_periods=range_period).min()
    roll_high = high.rolling(window=range_period, min_periods=range_period).max()
    range_size = roll_high - roll_low
    threshold_price = roll_low + percentile_threshold * range_size

    tick_avg_short = volume.rolling(window=tick_short_period, min_periods=tick_short_period).mean()
    tick_avg_long = volume.rolling(window=range_period, min_periods=range_period).mean()
    tick_ratio = tick_avg_short / tick_avg_long

    sma_trend = close.rolling(window=trend_sma_period, min_periods=trend_sma_period).mean()
    sma_exit = close.rolling(window=range_period, min_periods=range_period).mean()

    out = pd.DataFrame(index=df.index)
    out["roll_low"] = roll_low
    out["roll_high"] = roll_high
    out["range_size"] = range_size
    out["threshold_price"] = threshold_price
    out["tick_avg_short"] = tick_avg_short
    out["tick_avg_long"] = tick_avg_long
    out["tick_ratio"] = tick_ratio
    out["sma_trend"] = sma_trend
    out["sma_exit"] = sma_exit
    return out


def generate_signals(df, range_period, percentile_threshold, tick_short_period, tick_contraction_mult, trend_sma_period):
    close = df["close"]
    ind = indicators(df, range_period, percentile_threshold, tick_short_period, tick_contraction_mult, trend_sma_period)

    extreme_close = close < ind["threshold_price"]
    tick_contraction = ind["tick_avg_short"] < (ind["tick_avg_long"] * tick_contraction_mult)
    above_trend = close > ind["sma_trend"]

    entries = (extreme_close & tick_contraction & above_trend).fillna(False)

    sma_exit = ind["sma_exit"]
    cross_up = (close > sma_exit) & (close.shift(1) <= sma_exit.shift(1))
    cross_up = cross_up.fillna(False)

    idx_arr = np.arange(len(df))
    entry_marker = np.where(entries.values, idx_arr, -1)
    last_entry = pd.Series(entry_marker, index=df.index).replace(-1, np.nan).ffill()
    bars_since_entry = idx_arr - last_entry.values
    time_exit = pd.Series(
        np.where(np.isnan(last_entry.values), False, bars_since_entry >= MAX_HOLDING_BARS),
        index=df.index,
    )

    exits = (cross_up | time_exit).fillna(False)

    return entries, exits