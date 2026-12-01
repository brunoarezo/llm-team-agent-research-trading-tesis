import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entry": (15, 60, "int"),
    "n_exit": (10, 50, "int"),
    "slow_ma": (30, 150, "int"),
    "slope_lag": (5, 40, "int"),
}


def indicators(df, n_entry, n_exit, slow_ma, slope_lag):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    upper_channel = high.shift(1).rolling(window=n_entry, min_periods=n_entry).max()
    lower_channel = low.shift(1).rolling(window=n_exit, min_periods=n_exit).min()

    slow_ma_series = close.rolling(window=slow_ma, min_periods=slow_ma).mean()
    slow_ma_ref = slow_ma_series.shift(slope_lag)
    slope = slow_ma_series - slow_ma_ref

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["slow_ma"] = slow_ma_series
    out["slow_ma_ref"] = slow_ma_ref
    out["slope"] = slope
    out["close"] = close

    return out


def generate_signals(df, n_entry, n_exit, slow_ma, slope_lag):
    ind = indicators(df, n_entry, n_exit, slow_ma, slope_lag)
    close = df["close"]

    positive_slope = ind["slope"] > 0
    above_slow_ma = close > ind["slow_ma"]
    breakout_up = close > ind["upper_channel"]

    entries = breakout_up & positive_slope & above_slow_ma
    entries = entries.fillna(False)

    breakdown = close < ind["lower_channel"]
    slope_turns_negative = ~positive_slope

    exits = breakdown | slope_turns_negative
    exits = exits.fillna(False)

    return entries, exits