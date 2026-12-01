import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (40, 120, "int"),
    "fast_ma": (10, 35, "int"),
    "slope_lag": (5, 25, "int"),
    "pullback_lookback": (5, 25, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, slow_ma, fast_ma, slope_lag, pullback_lookback, hold_max):
    close = df["close"]
    low = df["low"]

    sma_slow = close.rolling(slow_ma).mean()
    sma_fast = close.rolling(fast_ma).mean()
    sma_slow_shifted = sma_slow.shift(slope_lag)
    slow_slope = sma_slow - sma_slow_shifted
    rolling_min_low = low.rolling(pullback_lookback).min()

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["slow_slope"] = slow_slope
    out["rolling_min_low"] = rolling_min_low
    out["close_above_slow"] = (close > sma_slow).astype(float)
    out["close_below_fast"] = (close < sma_fast).astype(float)
    out["not_breakdown"] = (low > rolling_min_low).astype(float)
    return out


def generate_signals(df, slow_ma, fast_ma, slope_lag, pullback_lookback, hold_max):
    close = df["close"]
    low = df["low"]

    sma_slow = close.rolling(slow_ma).mean()
    sma_fast = close.rolling(fast_ma).mean()
    sma_slow_shifted = sma_slow.shift(slope_lag)

    slope_up = sma_slow > sma_slow_shifted
    above_slow = close > sma_slow
    below_fast = close < sma_fast
    rolling_min_low = low.rolling(pullback_lookback).min()
    not_breakdown = low > rolling_min_low

    entries = (above_slow & slope_up & below_fast & not_breakdown).fillna(False)

    pullback_resolved = (close > sma_fast).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entries_arr = entries.to_numpy()
    resolved_arr = pullback_resolved.to_numpy()

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if resolved_arr[i] or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_pos = 0

    return entries, exits