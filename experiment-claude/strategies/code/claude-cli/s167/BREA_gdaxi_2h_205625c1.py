import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_entry": (10, 60, "int"),
    "trend_ma": (30, 150, "int"),
    "don_exit": (5, 40, "int"),
    "max_hold": (20, 200, "int"),
}


def indicators(df, don_entry, trend_ma, don_exit, max_hold):
    close = df["close"]

    rolling_high_entry = close.shift(1).rolling(window=don_entry).max()
    rolling_low_exit = close.shift(1).rolling(window=don_exit).min()
    trend_sma = close.rolling(window=trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_high_entry"] = rolling_high_entry
    out["rolling_low_exit"] = rolling_low_exit
    out["trend_sma"] = trend_sma
    out["close"] = close
    return out


def generate_signals(df, don_entry, trend_ma, don_exit, max_hold):
    ind = indicators(df, don_entry, trend_ma, don_exit, don_exit and max_hold)
    close = ind["close"]

    breakout_up = close > ind["rolling_high_entry"]
    above_trend = close > ind["trend_sma"]
    entries = (breakout_up & above_trend).fillna(False)

    breakdown = (close < ind["rolling_low_exit"]).fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    breakdown_arr = breakdown.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if breakdown_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits