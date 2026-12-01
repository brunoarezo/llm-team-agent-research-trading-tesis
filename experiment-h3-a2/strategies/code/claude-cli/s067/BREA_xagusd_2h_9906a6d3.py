import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "mult_vol": (1.0, 3.0, "float"),
    "exit_ma": (5, 30, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, lookback, mult_vol, exit_ma, hold_max):
    prev_high = df["high"].shift(1).rolling(lookback).max()
    prev_vol_avg = df["volume"].shift(1).rolling(lookback).mean()
    vol_ratio = df["volume"] / prev_vol_avg
    exit_ma_series = df["close"].rolling(exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["prev_high"] = prev_high
    out["prev_vol_avg"] = prev_vol_avg
    out["vol_ratio"] = vol_ratio
    out["exit_ma"] = exit_ma_series
    return out


def generate_signals(df, lookback, mult_vol, exit_ma, hold_max):
    ind = indicators(df, lookback, mult_vol, exit_ma, hold_max)

    breakout = df["close"] > ind["prev_high"]
    vol_expansion = df["volume"] > (mult_vol * ind["prev_vol_avg"])

    entries = (breakout & vol_expansion).fillna(False)

    below_ma = (df["close"] < ind["exit_ma"]).fillna(False)

    exits = pd.Series(False, index=df.index)
    bars_since_entry = None
    in_position = False

    entries_arr = entries.to_numpy()
    below_ma_arr = below_ma.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    bars_held = 0
    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if below_ma_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

        if entries_arr[i] and not in_position:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits