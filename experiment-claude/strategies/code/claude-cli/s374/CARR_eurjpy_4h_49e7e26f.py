import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (80, 260, "int"),
    "slope_lookback": (10, 60, "int"),
    "lookback": (10, 60, "int"),
    "pullback_pct": (0.10, 0.45, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, slow_ma, slope_lookback, lookback, pullback_pct, hold_max):
    close = df["close"]

    sma_slow = close.rolling(slow_ma).mean()
    sma_slow_prev = sma_slow.shift(slope_lookback)
    slope = sma_slow - sma_slow_prev

    high_n = df["high"].rolling(lookback).max()
    low_n = df["low"].rolling(lookback).min()
    range_n = high_n - low_n

    pullback_level = low_n + pullback_pct * range_n
    exit_level = low_n + 0.75 * range_n

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_slow_prev"] = sma_slow_prev
    out["slope"] = slope
    out["high_n"] = high_n
    out["low_n"] = low_n
    out["range_n"] = range_n
    out["pullback_level"] = pullback_level
    out["exit_level"] = exit_level
    out["close"] = close

    return out


def generate_signals(df, slow_ma, slope_lookback, lookback, pullback_pct, hold_max):
    ind = indicators(df, slow_ma, slope_lookback, lookback, pullback_pct, hold_max)
    close = df["close"]

    trend_up = (close > ind["sma_slow"]) & (ind["slope"] > 0)
    pullback_cond = close < ind["pullback_level"]

    entries_raw = trend_up & pullback_cond
    entries_raw = entries_raw.fillna(False)

    recovery_exit = close > ind["exit_level"]
    trend_break_exit = close < ind["sma_slow"]
    exits_raw = (recovery_exit | trend_break_exit).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entries_arr = entries_raw.to_numpy()
    exits_arr = exits_raw.to_numpy()

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exits_arr[i] or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits