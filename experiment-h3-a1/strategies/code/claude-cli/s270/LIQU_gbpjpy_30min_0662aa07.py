import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "drop_atr": (0.5, 3.0, "float"),
    "tick_mult": (1.2, 4.0, "float"),
    "close_pos_max": (0.15, 0.5, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, atr_n, drop_atr, tick_mult, close_pos_max, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    body_drop = open_ - close
    drop_threshold = drop_atr * atr

    vol_ma = volume.rolling(100, min_periods=100).mean()
    tick_threshold = tick_mult * vol_ma

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["body_drop"] = body_drop
    out["drop_threshold"] = drop_threshold
    out["vol_ma"] = vol_ma
    out["tick_threshold"] = tick_threshold
    out["close_pos"] = close_pos
    return out


def generate_signals(df, atr_n, drop_atr, tick_mult, close_pos_max, hold_max):
    ind = indicators(df, atr_n, drop_atr, tick_mult, close_pos_max, hold_max)
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    is_down_bar = (close - open_) < 0
    big_drop = ind["body_drop"] > ind["drop_threshold"]
    high_activity = volume > ind["tick_threshold"]
    lower_third = ind["close_pos"] < close_pos_max

    raw_entry = is_down_bar & big_drop & high_activity & lower_third
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_open = np.nan
    bars_since_entry = 0

    close_vals = close.values
    open_vals = open_.values
    entry_signal_vals = raw_entry.values

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entry_signal_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_open = open_vals[i]
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            recovered = close_vals[i] > entry_open
            timed_out = bars_since_entry >= hold_max
            if recovered or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_open = np.nan
                bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits