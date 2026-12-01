import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (50, 250, "int"),
    "lookback": (5, 30, "int"),
    "depth_atr": (0.1, 2.0, "float"),
    "atr_period": (7, 28, "int"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, trend_ma, lookback, depth_atr, atr_period, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    rolling_low = low.rolling(lookback).min()
    rolling_high = high.rolling(lookback).max()
    midpoint = (high + low) / 2.0

    is_uptrend = close > sma_trend
    is_deepest_low = low <= rolling_low
    closed_above_mid = close > midpoint
    pullback_depth_ok = close < (rolling_high - depth_atr * atr)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["rolling_low"] = rolling_low
    out["rolling_high"] = rolling_high
    out["midpoint"] = midpoint
    out["is_uptrend"] = is_uptrend
    out["is_deepest_low"] = is_deepest_low
    out["closed_above_mid"] = closed_above_mid
    out["pullback_depth_ok"] = pullback_depth_ok

    return out


def generate_signals(df, trend_ma, lookback, depth_atr, atr_period, hold_bars):
    ind = indicators(df, trend_ma, lookback, depth_atr, atr_period, hold_bars)
    close = df["close"]

    entries = (
        ind["is_uptrend"]
        & ind["is_deepest_low"]
        & ind["closed_above_mid"]
        & ind["pullback_depth_ok"]
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    sma_vals = ind["sma_trend"].to_numpy()
    rolling_high_vals = ind["rolling_high"].to_numpy()

    for entry_pos in entry_positions:
        breakout_level = rolling_high_vals[entry_pos]
        max_pos = min(entry_pos + hold_bars, n - 1)
        exit_pos = None
        for j in range(entry_pos + 1, max_pos + 1):
            cond_breakout = (
                not np.isnan(breakout_level) and close_vals[j] > breakout_level
            )
            cond_trend_break = (
                not np.isnan(sma_vals[j]) and close_vals[j] < sma_vals[j]
            )
            if cond_breakout or cond_trend_break:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = max_pos
        exits.iloc[exit_pos] = True

    return entries, exits