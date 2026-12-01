import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "trend_n": (30, 150, "int"),
    "exit_n": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, donchian_n, trend_n, exit_n, hold_max):
    close = df["close"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    trend_ma = close.rolling(trend_n).mean()
    exit_low = close.shift(1).rolling(exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["trend_ma"] = trend_ma
    out["exit_low"] = exit_low
    out["close_above_high"] = close - donchian_high
    out["close_above_trend"] = close - trend_ma
    out["close_below_exit"] = close - exit_low
    return out


def generate_signals(df, donchian_n, trend_n, exit_n, hold_max):
    close = df["close"]
    n = len(df)

    donchian_high = close.shift(1).rolling(donchian_n).max()
    trend_ma = close.rolling(trend_n).mean()
    exit_low = close.shift(1).rolling(exit_n).min()

    breakout = close > donchian_high
    above_trend = close > trend_ma
    raw_entry = breakout & above_trend

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    close_vals = close.values
    exit_low_vals = exit_low.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_in_position += 1
            exit_signal = False
            if not np.isnan(exit_low_vals[i]) and close_vals[i] < exit_low_vals[i]:
                exit_signal = True
            if bars_in_position >= hold_max:
                exit_signal = True
            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if i > 0 and raw_entry_vals[i - 1]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0

    return entries, exits