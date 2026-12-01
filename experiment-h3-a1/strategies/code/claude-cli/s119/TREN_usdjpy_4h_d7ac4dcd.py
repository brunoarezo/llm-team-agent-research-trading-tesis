import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ema_rapida": (10, 40, "int"),
    "ema_lenta": (40, 120, "int"),
    "pendiente_n": (5, 30, "int"),
    "atr_n": (10, 30, "int"),
    "atr_mult": (2.0, 6.0, "float"),
}


def indicators(df, ema_rapida, ema_lenta, pendiente_n, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema_fast = close.ewm(span=ema_rapida, adjust=False, min_periods=ema_rapida).mean()
    ema_slow = close.ewm(span=ema_lenta, adjust=False, min_periods=ema_lenta).mean()

    ema_slow_prev = ema_slow.shift(pendiente_n)
    slope = ema_slow - ema_slow_prev

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_n, adjust=False, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["ema_slow_prev"] = ema_slow_prev
    out["slope"] = slope
    out["atr"] = atr
    return out


def generate_signals(df, ema_rapida, ema_lenta, pendiente_n, atr_n, atr_mult):
    ind = indicators(df, ema_rapida, ema_lenta, pendiente_n, atr_n, atr_mult)
    close = df["close"]

    ema_fast = ind["ema_fast"]
    ema_slow = ind["ema_slow"]
    slope = ind["slope"]
    atr = ind["atr"]

    ema_fast_prev = ema_fast.shift(1)
    ema_slow_prev_bar = ema_slow.shift(1)

    cross_up = (ema_fast_prev <= ema_slow_prev_bar) & (ema_fast > ema_slow)
    cross_down = (ema_fast_prev >= ema_slow_prev_bar) & (ema_fast < ema_slow)

    slope_positive = slope > 0

    entries = cross_up & slope_positive
    entries = entries.fillna(False)

    n = len(df)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    cross_down_vals = cross_down.fillna(False).values
    atr_vals = atr.values
    entries_vals = entries.values

    in_position = False
    running_max_close = -np.inf

    for i in range(n):
        if in_position:
            if close_vals[i] > running_max_close:
                running_max_close = close_vals[i]

            trailing_stop = running_max_close - atr_mult * atr_vals[i]
            stop_hit = (not np.isnan(atr_vals[i])) and (close_vals[i] < trailing_stop)

            if cross_down_vals[i] or stop_hit:
                exits[i] = True
                in_position = False
                running_max_close = -np.inf
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            running_max_close = close_vals[i]

    exits = pd.Series(exits, index=df.index)

    return entries, exits