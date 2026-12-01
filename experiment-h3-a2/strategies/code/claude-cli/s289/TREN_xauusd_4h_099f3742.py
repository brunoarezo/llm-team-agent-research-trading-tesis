import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_fast_n": (5, 30, "int"),
    "ema_slow_n": (30, 100, "int"),
    "slope_n": (2, 10, "int"),
    "exit_n": (2, 10, "int"),
}


def indicators(df, ema_fast_n, ema_slow_n, slope_n, exit_n):
    close = df["close"]

    ema_fast = close.ewm(span=ema_fast_n, adjust=False).mean()
    ema_slow = close.ewm(span=ema_slow_n, adjust=False).mean()

    slope_up = ema_slow.diff() > 0
    slope_up_count = slope_up.rolling(slope_n).sum()
    slope_ok = slope_up_count >= slope_n

    below_fast = close < ema_fast
    below_fast_count = below_fast.rolling(exit_n).sum()
    exit_weak_fast = below_fast_count >= exit_n

    bearish_cross = ema_fast < ema_slow

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["slope_up"] = slope_up
    out["slope_up_count"] = slope_up_count
    out["slope_ok"] = slope_ok
    out["below_fast_count"] = below_fast_count
    out["exit_weak_fast"] = exit_weak_fast
    out["bearish_cross"] = bearish_cross

    return out


def generate_signals(df, ema_fast_n, ema_slow_n, slope_n, exit_n):
    ind = indicators(df, ema_fast_n, ema_slow_n, slope_n, exit_n)
    close = df["close"]

    trend_up = close > ind["ema_slow"]
    fast_above_slow = ind["ema_fast"] > ind["ema_slow"]

    entries = trend_up & fast_above_slow & ind["slope_ok"]
    exits = ind["exit_weak_fast"] | ind["bearish_cross"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits