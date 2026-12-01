import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "trend_n": (60, 300, "int"),
    "hold_bars": (4, 14, "int"),
}


def indicators(df, hora_entrada, trend_n, hold_bars):
    close = df["close"]

    sma = close.rolling(window=trend_n, min_periods=trend_n).mean()
    half = max(int(trend_n / 2), 1)
    sma_prev = sma.shift(half)
    slope = sma - sma_prev

    hour = df.index.hour
    is_entry_hour = pd.Series(hour == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_prev_half"] = sma_prev
    out["slope"] = slope
    out["above_sma"] = close > sma
    out["is_entry_hour"] = is_entry_hour
    return out


def generate_signals(df, hora_entrada, trend_n, hold_bars):
    ind = indicators(df, hora_entrada, trend_n, hold_bars)

    long_ok = (ind["above_sma"]) & (ind["slope"] > 0)
    entries = ind["is_entry_hour"] & long_ok
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exits_arr = np.zeros(n, dtype=bool)
    for i in entry_idx:
        j = i + hold_bars
        if j < n:
            exits_arr[j] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits