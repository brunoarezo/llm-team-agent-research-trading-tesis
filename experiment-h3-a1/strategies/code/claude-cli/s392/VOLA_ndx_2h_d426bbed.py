import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "range_pct": (60.0, 98.0, "float"),
    "sma_n": (30, 250, "int"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, range_pct, sma_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    bar_range = (high - low) / close

    rank_pct = bar_range.rolling(250, min_periods=50).apply(
        lambda x: (x.rank(pct=True).iloc[-1]) * 100.0, raw=False
    )

    close_pos_in_range = (close - low) / (high - low).replace(0, np.nan)

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    out = pd.DataFrame({
        "bar_range": bar_range,
        "range_rank_pct": rank_pct,
        "close_pos_in_range": close_pos_in_range,
        "sma": sma,
    }, index=df.index)

    return out


def generate_signals(df, range_pct, sma_n, hold_max):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, range_pct, sma_n, hold_max)

    extreme_range = ind["range_rank_pct"] > range_pct
    lower_third = ind["close_pos_in_range"] < 0.33
    above_trend = close > ind["sma"]

    entries = (extreme_range & lower_third & above_trend).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan

    entries_arr = entries.values
    high_arr = high.values
    close_arr = close.values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close_arr[i] > entry_high:
                exits_arr[i] = True
                in_position = False
            elif bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_high = high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits