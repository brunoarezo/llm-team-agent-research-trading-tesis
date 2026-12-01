import pandas as pd
import numpy as np

PARAM_SPACE = {
    "prior_window_bars": (8, 48, "int"),
    "exit_window_bars": (4, 30, "int"),
    "max_hold_bars": (8, 60, "int"),
}


def indicators(df, prior_window_bars, exit_window_bars, max_hold_bars):
    prior_high = df["high"].shift(1).rolling(window=prior_window_bars, min_periods=prior_window_bars).max()
    exit_low = df["low"].shift(1).rolling(window=exit_window_bars, min_periods=exit_window_bars).min()

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["exit_low"] = exit_low
    out["close"] = df["close"]
    return out


def generate_signals(df, prior_window_bars, exit_window_bars, max_hold_bars):
    ind = indicators(df, prior_window_bars, exit_window_bars, max_hold_bars)

    prior_high = ind["prior_high"]
    exit_low = ind["exit_low"]
    close = df["close"]

    breakout = close > prior_high
    breakout = breakout.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    exit_low_vals = exit_low.values
    breakout_vals = breakout.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_level = exit_low_vals[i]
            lost_level = (not np.isnan(exit_level)) and (close_vals[i] < exit_level)
            time_exit = bars_in_trade >= max_hold_bars
            if lost_level or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if i > 0 and breakout_vals[i - 1]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits