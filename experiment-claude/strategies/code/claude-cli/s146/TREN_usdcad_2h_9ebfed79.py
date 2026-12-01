import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_period": (5, 30, "int"),
    "slow_period": (20, 100, "int"),
    "structure_lookback": (5, 60, "int"),
    "max_hold_bars": (5, 60, "int"),
}


def indicators(df, fast_period, slow_period, structure_lookback, max_hold_bars):
    ma_fast = df["close"].rolling(window=fast_period, min_periods=fast_period).mean()
    ma_slow = df["close"].rolling(window=slow_period, min_periods=slow_period).mean()
    roll_min_low = df["low"].rolling(window=structure_lookback, min_periods=structure_lookback).min()

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = ma_fast
    out["ma_slow"] = ma_slow
    out["roll_min_low"] = roll_min_low
    return out


def generate_signals(df, fast_period, slow_period, structure_lookback, max_hold_bars):
    ind = indicators(df, fast_period, slow_period, structure_lookback, max_hold_bars)
    ma_fast = ind["ma_fast"]
    ma_slow = ind["ma_slow"]
    roll_min_low = ind["roll_min_low"]

    close = df["close"]
    low = df["low"]

    trend_up = ma_fast > ma_slow
    trend_up_sustained = trend_up & trend_up.shift(1).fillna(False)

    pullback_touch = (low <= ma_fast) & (close > ma_fast)
    structure_intact = close > roll_min_low

    raw_entries = trend_up_sustained & pullback_touch & structure_intact
    raw_entries = raw_entries.fillna(False)

    trend_exit = (close < ma_slow).fillna(False)

    n = len(df)
    entries_arr = raw_entries.to_numpy()
    trend_exit_arr = trend_exit.to_numpy()

    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if trend_exit_arr[i]:
                final_exits[i] = True
                in_position = False
                bars_in_pos = 0
            elif bars_in_pos >= max_hold_bars:
                final_exits[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries_arr[i]:
                final_entries[i] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(final_entries, index=df.index)
    exits = pd.Series(final_exits, index=df.index)

    return entries, exits