import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (5, 30, "int"),
    "close_hour": (13, 21, "int"),
    "open_hour": (0, 8, "int"),
    "max_hold_bars": (2, 12, "int"),
}


def indicators(df, sma_n, close_hour, open_hour, max_hold_bars):
    close = df["close"]
    sma = close.rolling(sma_n, min_periods=sma_n).mean()
    hour = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["close_prev"] = close.shift(1)
    out["is_close_bar"] = pd.Series(hour == close_hour, index=df.index)
    out["is_open_bar"] = pd.Series(hour == open_hour, index=df.index)
    out["above_sma"] = close > sma
    out["above_prev_close"] = close > out["close_prev"]
    return out


def generate_signals(df, sma_n, close_hour, open_hour, max_hold_bars):
    ind = indicators(df, sma_n, close_hour, open_hour, max_hold_bars)

    firm_close = ind["above_prev_close"] & ind["above_sma"]
    entries = (ind["is_close_bar"] & firm_close).fillna(False)

    exits_scheduled = ind["is_open_bar"].fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)
    scheduled_exit_arr = exits_scheduled.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if scheduled_exit_arr[i] or bars_held >= max_hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits