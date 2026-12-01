import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_channel": (15, 60, "int"),
    "exit_channel": (7, 30, "int"),
    "trend_len": (10, 60, "int"),
    "trend_lag": (3, 20, "int"),
}


def indicators(df, entry_channel, exit_channel, trend_len, trend_lag):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    entry_high = high.rolling(entry_channel).max().shift(1)
    exit_low = low.rolling(exit_channel).min().shift(1)

    trend_ma = close.rolling(trend_len).mean()
    trend_ma_lagged = trend_ma.shift(trend_lag)
    trend_slope = trend_ma - trend_ma_lagged

    out = pd.DataFrame(index=df.index)
    out["entry_high"] = entry_high
    out["exit_low"] = exit_low
    out["trend_ma"] = trend_ma
    out["trend_ma_lagged"] = trend_ma_lagged
    out["trend_slope"] = trend_slope
    return out


def generate_signals(df, entry_channel, exit_channel, trend_len, trend_lag):
    ind = indicators(df, entry_channel, exit_channel, trend_len, trend_lag)
    close = df["close"]

    breakout_up = close > ind["entry_high"]
    trend_up = ind["trend_slope"] > 0
    entries = (breakout_up & trend_up).fillna(False)

    breakdown = close < ind["exit_low"]
    trend_down = ind["trend_slope"] < 0
    exits = (breakdown | trend_down).fillna(False)

    return entries, exits