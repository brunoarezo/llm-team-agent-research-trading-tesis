import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (20, 80, "int"),
    "exit_n": (10, 50, "int"),
    "atr_n": (7, 30, "int"),
    "stop_atr": (1.5, 5.0, "float"),
    "range_lookback": (100, 400, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, entry_n, exit_n, atr_n, stop_atr, range_lookback):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    atr_median = atr.rolling(range_lookback, min_periods=range_lookback).median()

    upper_channel = close.shift(1).rolling(entry_n, min_periods=entry_n).max()
    lower_channel = close.shift(1).rolling(exit_n, min_periods=exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["range_expansion"] = atr - atr_median
    return out


def generate_signals(df, entry_n, exit_n, atr_n, stop_atr, range_lookback):
    close = df["close"]
    ind = indicators(df, entry_n, exit_n, atr_n, stop_atr, range_lookback)

    upper_channel = ind["upper_channel"]
    lower_channel = ind["lower_channel"]
    atr = ind["atr"]
    atr_median = ind["atr_median"]

    breakout = close > upper_channel
    expansion_filter = atr > atr_median
    valid = upper_channel.notna() & atr.notna() & atr_median.notna()

    entries = (breakout & expansion_filter & valid).fillna(False)

    channel_exit = (close < lower_channel).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    channel_exit_arr = channel_exit.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    running_max = -np.inf

    for i in range(n):
        if in_position:
            if not np.isnan(close_arr[i]):
                running_max = max(running_max, close_arr[i])

            stop_level = running_max - stop_atr * atr_arr[i] if not np.isnan(atr_arr[i]) else -np.inf
            stop_hit = close_arr[i] < stop_level

            if channel_exit_arr[i] or stop_hit:
                exits_arr[i] = True
                in_position = False
                running_max = -np.inf

            if entries_arr[i] and not in_position:
                in_position = True
                running_max = close_arr[i]
        else:
            if entries_arr[i]:
                in_position = True
                running_max = close_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits