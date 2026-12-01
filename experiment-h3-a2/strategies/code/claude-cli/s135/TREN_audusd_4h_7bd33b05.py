import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (50, 250, "int"),
    "n_look": (10, 40, "int"),
    "k_atr": (0.3, 2.0, "float"),
    "hold_max": (10, 60, "int"),
    "slope_lookback": (5, 40, "int"),
}


def indicators(df, n_trend, n_look, k_atr, hold_max, slope_lookback):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(n_trend).mean()
    sma_trend_ref = sma_trend.shift(slope_lookback)
    slope_up = sma_trend - sma_trend_ref

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    recent_high = high.rolling(n_look).max()
    pullback_level = recent_high - k_atr * atr14
    recent_high_prev = recent_high.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_ref"] = sma_trend_ref
    out["slope_up"] = slope_up
    out["atr14"] = atr14
    out["recent_high"] = recent_high
    out["pullback_level"] = pullback_level
    out["recent_high_prev"] = recent_high_prev
    return out


def generate_signals(df, n_trend, n_look, k_atr, hold_max, slope_lookback):
    close = df["close"]
    ind = indicators(df, n_trend, n_look, k_atr, hold_max, slope_lookback)

    uptrend = close > ind["sma_trend"]
    positive_slope = ind["slope_up"] > 0
    pullback = close < ind["pullback_level"]

    entries = (uptrend & positive_slope & pullback).fillna(False)

    entry_arr = entries.to_numpy()
    bars_since = np.full(len(entry_arr), -1, dtype=np.int64)
    counter = -1
    for i in range(len(entry_arr)):
        if entry_arr[i]:
            counter = 0
        elif counter >= 0:
            counter += 1
        bars_since[i] = counter

    hold_exit = pd.Series(bars_since, index=df.index) >= hold_max

    breakout_exit = (close > ind["recent_high_prev"]).fillna(False)
    trend_break_exit = (close < ind["sma_trend"]).fillna(False)

    exits = (breakout_exit | trend_break_exit | hold_exit).fillna(False)

    return entries, exits