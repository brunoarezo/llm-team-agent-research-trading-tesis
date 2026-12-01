import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (10, 60, "int"),
    "exit_n": (5, 40, "int"),
    "fast_ma": (5, 30, "int"),
    "slow_ma": (20, 100, "int"),
}


def indicators(df, entry_n, exit_n, fast_ma, slow_ma):
    close = df["close"]

    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)

    entry_channel_high = prev_high.rolling(window=entry_n, min_periods=entry_n).max()
    exit_channel_low = prev_low.rolling(window=exit_n, min_periods=exit_n).min()

    ma_fast = close.rolling(window=fast_ma, min_periods=fast_ma).mean()
    ma_slow = close.rolling(window=slow_ma, min_periods=slow_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["entry_channel_high"] = entry_channel_high
    out["exit_channel_low"] = exit_channel_low
    out["ma_fast"] = ma_fast
    out["ma_slow"] = ma_slow
    out["ma_diff"] = ma_fast - ma_slow

    return out


def generate_signals(df, entry_n, exit_n, fast_ma, slow_ma):
    ind = indicators(df, entry_n, exit_n, fast_ma, slow_ma)
    close = df["close"]

    breakout_up = close > ind["entry_channel_high"]
    trend_up = ind["ma_fast"] > ind["ma_slow"]

    entries = breakout_up & trend_up

    breakdown = close < ind["exit_channel_low"]
    ma_cross_down = ind["ma_fast"] < ind["ma_slow"]

    exits = breakdown | ma_cross_down

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits