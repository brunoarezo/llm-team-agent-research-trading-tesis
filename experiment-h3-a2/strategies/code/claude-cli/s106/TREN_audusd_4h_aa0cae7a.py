import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),
    "slow_n": (20, 100, "int"),
    "exit_n": (10, 60, "int"),
}


def indicators(df, fast_n, slow_n, exit_n):
    ema_fast = df["close"].ewm(span=fast_n, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow_n, adjust=False).mean()
    exit_low = df["low"].rolling(window=exit_n, min_periods=exit_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["exit_low"] = exit_low
    return out


def generate_signals(df, fast_n, slow_n, exit_n):
    ind = indicators(df, fast_n, slow_n, exit_n)
    ema_fast = ind["ema_fast"]
    ema_slow = ind["ema_slow"]
    exit_low = ind["exit_low"]

    cross_up = (ema_fast > ema_slow) & (ema_fast.shift(1) <= ema_slow.shift(1))
    cross_down = (ema_fast < ema_slow) & (ema_fast.shift(1) >= ema_slow.shift(1))

    entries = cross_up & (df["close"] > ema_slow)
    exits = cross_down | (df["close"] < exit_low)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits