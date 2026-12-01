import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (5, 30, "int"),
    "trend_n": (30, 150, "int"),
    "exit_n": (3, 20, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, don_n, trend_n, exit_n, hold_max):
    close = df["close"]

    highest_close_entry = close.shift(1).rolling(window=don_n, min_periods=don_n).max()
    lowest_close_exit = close.shift(1).rolling(window=exit_n, min_periods=exit_n).min()
    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["highest_close_entry"] = highest_close_entry
    out["lowest_close_exit"] = lowest_close_exit
    out["trend_ma"] = trend_ma
    out["hold_max"] = hold_max
    return out


def generate_signals(df, don_n, trend_n, exit_n, hold_max):
    close = df["close"]

    highest_close_entry = close.shift(1).rolling(window=don_n, min_periods=don_n).max()
    lowest_close_exit = close.shift(1).rolling(window=exit_n, min_periods=exit_n).min()
    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    breakout = close > highest_close_entry
    above_trend = close > trend_ma
    raw_entry = breakout & above_trend

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    lowest_exit_vals = lowest_close_exit.values
    trend_ma_vals = trend_ma.values
    raw_entry_vals = raw_entry.values

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            channel_exit = (
                not np.isnan(lowest_exit_vals[i])
                and close_vals[i] < lowest_exit_vals[i]
            )
            trend_exit = (
                not np.isnan(trend_ma_vals[i])
                and close_vals[i] < trend_ma_vals[i]
            )
            time_exit = bars_in_position >= hold_max

            if channel_exit or trend_exit or time_exit:
                exits[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits