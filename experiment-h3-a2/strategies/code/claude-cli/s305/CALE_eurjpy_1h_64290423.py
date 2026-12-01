import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "entry_hour": (0, 23, "int"),
    "ma_n": (10, 100, "int"),
    "hold_bars": (2, 40, "int"),
    "stop_lookback": (2, 10, "int"),
}


def indicators(df, entry_dow, entry_hour, ma_n, hold_bars, stop_lookback):
    close = df["close"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    above_ma = (close > ma).astype(float)

    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    is_slot = ((dow == entry_dow) & (hour == entry_hour)).astype(float)

    stop_level = close.shift(1).rolling(window=stop_lookback, min_periods=stop_lookback).min()

    out = pd.DataFrame(
        {
            "ma": ma,
            "above_ma": above_ma,
            "dow": dow,
            "hour": hour,
            "is_slot": is_slot,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_dow, entry_hour, ma_n, hold_bars, stop_lookback):
    close = df["close"]
    n = len(df)

    ind = indicators(df, entry_dow, entry_hour, ma_n, hold_bars, stop_lookback)

    entries = (ind["is_slot"] == 1.0) & (close > ind["ma"])
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    stop_vals = ind["stop_level"].to_numpy()

    for pos in entry_positions:
        time_exit_pos = pos + hold_bars
        exit_pos = None

        # scan forward bar by bar for structural stop or time exit
        limit = min(time_exit_pos, n - 1)
        for i in range(pos + 1, limit + 1):
            stop_ref = stop_vals[pos]  # stop level fixed at entry time (known at entry)
            if not np.isnan(stop_ref) and close_vals[i] < stop_ref:
                exit_pos = i
                break
        if exit_pos is None:
            if time_exit_pos < n:
                exit_pos = time_exit_pos
            else:
                exit_pos = n - 1

        exits.iloc[exit_pos] = True

    return entries, exits