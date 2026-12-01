import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "trend_n": (20, 100, "int"),
    "exit_n": (5, 30, "int"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, donchian_n, trend_n, exit_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(donchian_n).max().shift(1)
    donchian_low_exit = low.rolling(exit_n).min().shift(1)
    trend_sma = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["trend_sma"] = trend_sma
    out["close"] = close
    return out


def generate_signals(df, donchian_n, trend_n, exit_n, hold_max):
    ind = indicators(df, donchian_n, trend_n, exit_n, hold_max)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    above_trend = close > ind["trend_sma"]
    entries = (breakout & above_trend).fillna(False)

    exit_channel = (close < ind["donchian_low_exit"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_trade = 0

    entries_vals = entries.values
    exit_channel_vals = exit_channel.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_channel_vals[i] or bars_in_trade >= hold_max:
                exits_vals[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_vals[i]:
                in_position = True
                bars_in_trade = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits