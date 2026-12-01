import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entry": (10, 60, "int"),
    "n_exit": (5, 40, "int"),
    "n_trend": (20, 100, "int"),
    "slope_lag": (3, 20, "int"),
}


def indicators(df, n_entry, n_exit, n_trend, slope_lag):
    close = df["close"]

    upper_entry_channel = close.shift(1).rolling(n_entry).max()
    lower_exit_channel = close.shift(1).rolling(n_exit).min()

    trend_ma = close.rolling(n_trend).mean()
    trend_ma_lagged = trend_ma.shift(slope_lag)
    trend_slope = trend_ma - trend_ma_lagged

    out = pd.DataFrame(index=df.index)
    out["upper_entry_channel"] = upper_entry_channel
    out["lower_exit_channel"] = lower_exit_channel
    out["trend_ma"] = trend_ma
    out["trend_ma_lagged"] = trend_ma_lagged
    out["trend_slope"] = trend_slope
    return out


def generate_signals(df, n_entry, n_exit, n_trend, slope_lag):
    ind = indicators(df, n_entry, n_exit, n_trend, slope_lag)
    close = df["close"]

    slope_positive = ind["trend_slope"] > 0
    slope_negative = ind["trend_slope"] < 0

    breakout_up = close > ind["upper_entry_channel"]
    breakdown_short = close < ind["lower_exit_channel"]

    entries = (breakout_up & slope_positive).fillna(False)
    exits = (breakdown_short | slope_negative).fillna(False)

    return entries, exits