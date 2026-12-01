import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (30, 200, "int"),
    "pullback_atr": (0.3, 2.5, "float"),
    "atr_lookback": (10, 40, "int"),
    "exit_lookback": (5, 40, "int"),
    "max_hold": (15, 120, "int"),
}


def indicators(df, trend_ma, pullback_atr, atr_lookback, exit_lookback, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_ma, min_periods=trend_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_lookback, min_periods=atr_lookback).mean()

    high_5 = high.rolling(5, min_periods=5).max()
    pullback_size = high_5 - low

    exit_low = low.rolling(exit_lookback, min_periods=exit_lookback).min()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["pullback_size"] = pullback_size
    out["pullback_threshold"] = pullback_atr * atr
    out["exit_low"] = exit_low
    out["close"] = close
    return out


def generate_signals(df, trend_ma, pullback_atr, atr_lookback, exit_lookback, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_ma, min_periods=trend_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_lookback, min_periods=atr_lookback).mean()

    high_5 = high.rolling(5, min_periods=5).max()
    pullback_size = high_5 - low

    exit_low = low.rolling(exit_lookback, min_periods=exit_lookback).min()

    uptrend = close > sma_trend
    had_pullback = pullback_size >= (pullback_atr * atr)
    resumed = close > prev_close

    entries = (uptrend & had_pullback & resumed).fillna(False)

    exit_breakdown = (close < exit_low).fillna(False)

    entries = entries.to_numpy()
    exit_breakdown = exit_breakdown.to_numpy()
    n = len(df)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_breakdown[i] or bars_in_trade >= max_hold:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries[i]:
                in_position = True
                bars_in_trade = 0

    entries_series = pd.Series(entries, index=df.index)
    exits_series = pd.Series(exits, index=df.index)
    return entries_series, exits_series