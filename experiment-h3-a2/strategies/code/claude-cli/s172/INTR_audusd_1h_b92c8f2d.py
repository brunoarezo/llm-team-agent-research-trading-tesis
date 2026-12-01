import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "ret_max": (-0.003, 0.003, "float"),
    "range_mult": (0.2, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, entry_hour, ret_max, range_mult, atr_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    bar_return = close.pct_change()
    bar_range = high - low

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    hour_of_day = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["bar_range"] = bar_range
    out["atr"] = atr
    out["hour_of_day"] = hour_of_day
    out["range_over_atr_thr"] = range_mult * atr

    return out


def generate_signals(df, entry_hour, ret_max, range_mult, atr_n, hold_bars):
    ind = indicators(df, entry_hour, ret_max, range_mult, atr_n, hold_bars)

    cond_hour = ind["hour_of_day"] == int(entry_hour)
    cond_ret = ind["bar_return"] < ret_max
    cond_range = ind["bar_range"] < ind["range_over_atr_thr"]

    entries = (cond_hour & cond_ret & cond_range).fillna(False)
    entries = entries.astype(bool)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits