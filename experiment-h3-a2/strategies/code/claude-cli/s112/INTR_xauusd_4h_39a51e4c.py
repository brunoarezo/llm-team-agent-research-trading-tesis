import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (10, 60, "int"),
    "pullback_n": (3, 15, "int"),
    "slope_n": (3, 12, "int"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, trend_n, pullback_n, slope_n, hold_max):
    close = df["close"]

    sma_trend = close.rolling(trend_n).mean()
    sma_slope = sma_trend - sma_trend.shift(slope_n)

    close_pullback_ago = close.shift(pullback_n)
    pullback_gap = close - close_pullback_ago

    rolling_high_pullback = close.shift(1).rolling(pullback_n).max()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_slope"] = sma_slope
    out["close_pullback_ago"] = close_pullback_ago
    out["pullback_gap"] = pullback_gap
    out["rolling_high_pullback"] = rolling_high_pullback
    return out


def generate_signals(df, trend_n, pullback_n, slope_n, hold_max):
    close = df["close"]

    ind = indicators(df, trend_n, pullback_n, slope_n, hold_max)

    uptrend = (close > ind["sma_trend"]) & (ind["sma_slope"] > 0)
    pullback = close < ind["close_pullback_ago"]

    raw_entry = uptrend & pullback
    entries = raw_entry.shift(1, fill_value=False)

    recovery = close > ind["rolling_high_pullback"]
    exits_recovery = recovery.shift(1, fill_value=False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)
    exits_recovery_arr = exits_recovery.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exits_recovery_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits