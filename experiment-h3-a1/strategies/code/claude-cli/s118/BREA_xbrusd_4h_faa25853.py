import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_n": (10, 40, "int"),
    "pos_min": (0.50, 0.85, "float"),
    "mult_atr": (0.5, 2.5, "float"),
    "salida_n": (5, 30, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, break_n, pos_min, mult_atr, salida_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    atr_n = 14

    prior_high = high.rolling(break_n).max().shift(1)

    bar_range = high - low
    safe_range = bar_range.replace(0, np.nan)
    close_pos = (close - low) / safe_range

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()
    range_over_atr = bar_range / atr.replace(0, np.nan)

    exit_ma = close.rolling(salida_n).mean()

    breakout = (close > prior_high).astype(float)

    out = pd.DataFrame(
        {
            "prior_high": prior_high,
            "bar_range": bar_range,
            "close_pos": close_pos,
            "atr": atr,
            "range_over_atr": range_over_atr,
            "exit_ma": exit_ma,
            "breakout": breakout,
        },
        index=df.index,
    )
    return out


def generate_signals(df, break_n, pos_min, mult_atr, salida_n, hold_max):
    ind = indicators(df, break_n, pos_min, mult_atr, salida_n, hold_max)
    close = df["close"]

    cond_breakout = close > ind["prior_high"]
    cond_pos = ind["close_pos"] > pos_min
    cond_range = ind["range_over_atr"] > mult_atr
    raw_entry = (cond_breakout & cond_pos & cond_range).fillna(False)

    below_ma = (close < ind["exit_ma"]).fillna(False)

    n = len(df)
    entry_vals = raw_entry.to_numpy()
    exit_ma_vals = below_ma.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_ma_vals[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits