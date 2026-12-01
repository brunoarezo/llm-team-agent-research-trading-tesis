import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sma_n": (10, 100, "int"),
    "hold_bars": (1, 5, "int"),
}


def _session_day_boundaries(df):
    idx = pd.DatetimeIndex(df.index)
    day = idx.normalize()
    day_arr = day.values
    n = len(day_arr)

    is_first_bar_of_day = np.zeros(n, dtype=bool)
    if n > 0:
        is_first_bar_of_day[0] = True
    if n > 1:
        is_first_bar_of_day[1:] = day_arr[1:] != day_arr[:-1]

    is_last_bar_of_day = np.zeros(n, dtype=bool)
    if n > 1:
        is_last_bar_of_day[:-1] = day_arr[:-1] != day_arr[1:]
    if n > 0:
        is_last_bar_of_day[-1] = True

    return (
        pd.Series(is_first_bar_of_day, index=df.index),
        pd.Series(is_last_bar_of_day, index=df.index),
    )


def indicators(df, sma_n, hold_bars):
    close = df["close"]
    sma_slow = close.rolling(window=sma_n, min_periods=sma_n).mean()
    is_first_bar_of_day, is_last_bar_of_day = _session_day_boundaries(df)

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["close_minus_sma"] = close - sma_slow
    out["is_last_bar_of_day"] = is_last_bar_of_day.astype(float)
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, sma_n, hold_bars):
    close = df["close"]
    sma_slow = close.rolling(window=sma_n, min_periods=sma_n).mean()
    _, is_last_bar_of_day = _session_day_boundaries(df)

    trend_up = close > sma_slow

    entries = (is_last_bar_of_day & trend_up).astype(bool)
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits