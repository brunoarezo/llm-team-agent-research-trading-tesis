import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (50, 250, "int"),
    "chan_n": (10, 60, "int"),
    "pos_entry": (0.05, 0.40, "float"),
    "pos_exit": (0.50, 0.95, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, trend_n, chan_n, pos_entry, pos_exit, max_hold):
    close = df["close"]

    sma_trend = close.rolling(trend_n).mean()

    chan_max = df["high"].rolling(chan_n).max()
    chan_min = df["low"].rolling(chan_n).min()
    chan_range = chan_max - chan_min

    chan_pos = (close - chan_min) / chan_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["chan_max"] = chan_max
    out["chan_min"] = chan_min
    out["chan_pos"] = chan_pos
    out["above_trend"] = close > sma_trend

    return out


def generate_signals(df, trend_n, chan_n, pos_entry, pos_exit, max_hold):
    ind = indicators(df, trend_n, chan_n, pos_entry, pos_exit, max_hold)

    above_trend = ind["above_trend"].fillna(False)
    chan_pos = ind["chan_pos"]

    raw_entry = above_trend & (chan_pos < pos_entry)
    raw_exit_signal = chan_pos > pos_exit

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    raw_entry_vals = raw_entry.to_numpy()
    raw_exit_vals = raw_exit_signal.fillna(False).to_numpy()

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if raw_exit_vals[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits