import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_window": (15, 60, "int"),
    "exit_window": (10, 50, "int"),
    "slope_window": (20, 100, "int"),
    "slope_confirm": (3, 20, "int"),
}


def indicators(df, entry_window, exit_window, slope_window, slope_confirm):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    entry_channel_high = high.shift(1).rolling(window=entry_window, min_periods=entry_window).max()
    exit_channel_low = low.shift(1).rolling(window=exit_window, min_periods=exit_window).min()

    slope_ma = close.rolling(window=slope_window, min_periods=slope_window).mean()
    slope_ma_prev = slope_ma.shift(slope_confirm)
    slope_rising = slope_ma > slope_ma_prev

    out = pd.DataFrame(index=df.index)
    out["entry_channel_high"] = entry_channel_high
    out["exit_channel_low"] = exit_channel_low
    out["slope_ma"] = slope_ma
    out["slope_ma_prev"] = slope_ma_prev
    out["slope_rising"] = slope_rising.astype(float)

    return out


def generate_signals(df, entry_window, exit_window, slope_window, slope_confirm):
    close = df["close"]

    ind = indicators(df, entry_window, exit_window, slope_window, slope_confirm)

    breakout = close > ind["entry_channel_high"]
    above_ma = close > ind["slope_ma"]
    ma_rising = ind["slope_rising"] == 1.0

    entries = breakout & above_ma & ma_rising
    entries = entries.fillna(False)

    breakdown = close < ind["exit_channel_low"]
    below_ma = close < ind["slope_ma"]

    exits = breakdown | below_ma
    exits = exits.fillna(False)

    return entries, exits