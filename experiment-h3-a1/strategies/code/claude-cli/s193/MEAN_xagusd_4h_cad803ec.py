import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "pct_rank": (0.03, 0.30, "float"),
    "vol_mult": (1.2, 3.5, "float"),
    "exit_ma": (10, 40, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, lookback, pct_rank, vol_mult, exit_ma, hold_max):
    low_min = df["low"].rolling(lookback).min()
    high_max = df["high"].rolling(lookback).max()
    range_size = high_max - low_min
    threshold = low_min + pct_rank * range_size

    vol_ma = df["volume"].rolling(20).mean()
    vol_ratio = df["volume"] / vol_ma

    exit_sma = df["close"].rolling(exit_ma).mean()

    bearish_body = (df["open"] - df["close"])

    out = pd.DataFrame(index=df.index)
    out["low_min"] = low_min
    out["high_max"] = high_max
    out["range_size"] = range_size
    out["threshold"] = threshold
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["exit_sma"] = exit_sma
    out["bearish_body"] = bearish_body
    return out


def generate_signals(df, lookback, pct_rank, vol_mult, exit_ma, hold_max):
    ind = indicators(df, lookback, pct_rank, vol_mult, exit_ma, hold_max)

    close_in_lower_decile = df["close"] <= ind["threshold"]
    vol_spike = df["volume"] > (vol_mult * ind["vol_ma"])
    bearish_close = df["close"] < df["open"]

    valid = ind["low_min"].notna() & ind["vol_ma"].notna()

    entries = close_in_lower_decile & vol_spike & bearish_close & valid
    entries = entries.fillna(False)

    exit_condition = df["close"] > ind["exit_sma"]
    exit_condition = exit_condition.fillna(False)

    exits = pd.Series(False, index=df.index)
    bars_in_trade = 0
    in_position = False

    entries_arr = entries.to_numpy()
    exit_cond_arr = exit_condition.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            if exit_cond_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits