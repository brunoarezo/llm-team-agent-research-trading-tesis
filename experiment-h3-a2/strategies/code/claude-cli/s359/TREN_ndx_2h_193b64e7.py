import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_slow": (80, 300, "int"),
    "sma_fast": (10, 60, "int"),
    "lookback": (5, 40, "int"),
    "pullback_atr": (0.3, 3.0, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, sma_slow, sma_fast, lookback, pullback_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_slow_line = close.rolling(sma_slow).mean()
    sma_fast_line = close.rolling(sma_fast).mean()

    rolling_max_close = close.rolling(lookback).max()
    pullback = rolling_max_close - close

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    pullback_in_atr = pullback / atr14

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow_line
    out["sma_fast"] = sma_fast_line
    out["rolling_max_close"] = rolling_max_close
    out["pullback"] = pullback
    out["atr14"] = atr14
    out["pullback_in_atr"] = pullback_in_atr

    return out


def generate_signals(df, sma_slow, sma_fast, lookback, pullback_atr, hold_max):
    close = df["close"]

    ind = indicators(df, sma_slow, sma_fast, lookback, pullback_atr, hold_max)

    sma_slow_line = ind["sma_slow"]
    sma_fast_line = ind["sma_fast"]
    pullback_in_atr = ind["pullback_in_atr"]

    uptrend = close > sma_slow_line
    below_fast = close < sma_fast_line
    contained_pullback = (pullback_in_atr >= 0) & (pullback_in_atr <= pullback_atr)

    entries = uptrend & below_fast & contained_pullback
    entries = entries.fillna(False)

    cross_back_above_fast = close > sma_fast_line
    cross_back_above_fast = cross_back_above_fast.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    exit_signal_arr = cross_back_above_fast.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_signal_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits