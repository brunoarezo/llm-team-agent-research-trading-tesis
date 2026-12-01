import numpy as np
import pandas as pd

PARAM_SPACE = {
    "mom_n": (5, 40, "int"),
    "mom_k": (0.1, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, mom_n, mom_k, atr_n, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    cum_return = close / close.shift(mom_n) - 1.0
    threshold = mom_k * atr / close

    bar_range = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / bar_range

    out = pd.DataFrame(
        {
            "cum_return": cum_return,
            "atr": atr,
            "threshold": threshold,
            "close_position": close_position,
        },
        index=df.index,
    )
    return out


def generate_signals(df, mom_n, mom_k, atr_n, max_hold):
    ind = indicators(df, mom_n, mom_k, atr_n, max_hold)

    raw_entry = (ind["cum_return"] > ind["threshold"]) & (ind["close_position"] > 0.66)
    raw_exit = ind["cum_return"] <= 0.0

    raw_entry_arr = raw_entry.fillna(False).to_numpy(dtype=bool, copy=True)
    raw_exit_arr = raw_exit.fillna(False).to_numpy(dtype=bool, copy=True)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if raw_exit_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits