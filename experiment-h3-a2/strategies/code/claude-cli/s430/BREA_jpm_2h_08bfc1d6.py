import pandas as pd
import numpy as np

PARAM_SPACE = {
    "high_len": (60, 600, "int"),
    "media_len": (150, 1600, "int"),
    "salida_len": (15, 180, "int"),
    "max_hold": (50, 650, "int"),
}


def indicators(df, high_len, media_len, salida_len, max_hold):
    close = df["close"]

    prev_close = close.shift(1)

    rolling_high = prev_close.rolling(window=high_len, min_periods=high_len).max()
    sma = close.rolling(window=media_len, min_periods=media_len).mean()
    rolling_low_exit = prev_close.rolling(window=salida_len, min_periods=salida_len).min()

    out = pd.DataFrame(index=df.index)
    out["rolling_high"] = rolling_high
    out["sma"] = sma
    out["rolling_low_exit"] = rolling_low_exit
    out["close"] = close
    return out


def generate_signals(df, high_len, media_len, salida_len, max_hold):
    close = df["close"]
    n = len(df)

    prev_close = close.shift(1)
    rolling_high = prev_close.rolling(window=high_len, min_periods=high_len).max()
    sma = close.rolling(window=media_len, min_periods=media_len).mean()
    rolling_low_exit = prev_close.rolling(window=salida_len, min_periods=salida_len).min()

    raw_entry = (close >= rolling_high) & (close > sma)
    raw_entry = raw_entry.fillna(False)

    raw_exit_channel = (close < rolling_low_exit)
    raw_exit_channel = raw_exit_channel.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_vals = raw_entry.to_numpy()
    exit_channel_vals = raw_exit_channel.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            if exit_channel_vals[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits