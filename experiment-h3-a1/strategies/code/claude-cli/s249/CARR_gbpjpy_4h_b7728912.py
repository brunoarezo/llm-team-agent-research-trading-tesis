import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 100, "int"),
    "pull_n": (5, 25, "int"),
    "atr_n": (7, 25, "int"),
    "pull_k": (0.2, 0.7, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, trend_n, pull_n, atr_n, pull_k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_trend = close.rolling(trend_n).mean()
    half = max(int(trend_n / 2), 1)
    sma_trend_prev = sma_trend.shift(half)
    sma_slope = sma_trend - sma_trend_prev

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    prev_high = high.shift(1)
    rolling_max_prev = prev_high.rolling(pull_n).max()

    pullback_dist = rolling_max_prev - close

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_slope"] = sma_slope
    out["atr"] = atr
    out["rolling_max_prev"] = rolling_max_prev
    out["pullback_dist"] = pullback_dist
    out["pullback_low_bound"] = pull_k * atr
    out["pullback_high_bound"] = 2 * pull_k * atr
    return out


def generate_signals(df, trend_n, pull_n, atr_n, pull_k, hold_max):
    close = df["close"]
    ind = indicators(df, trend_n, pull_n, atr_n, pull_k, hold_max)

    sma_trend = ind["sma_trend"]
    sma_slope = ind["sma_slope"]
    pullback_dist = ind["pullback_dist"]
    low_bound = ind["pullback_low_bound"]
    high_bound = ind["pullback_high_bound"]
    rolling_max_prev = ind["rolling_max_prev"]

    uptrend = (close > sma_trend) & (sma_slope > 0)
    shallow_pullback = (pullback_dist >= low_bound) & (pullback_dist <= high_bound)

    entries = uptrend & shallow_pullback
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_target = np.nan

    close_vals = close.values
    sma_vals = sma_trend.values
    target_vals = rolling_max_prev.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = (
                not np.isnan(entry_target) and close_vals[i] > entry_target
            )
            below_sma = (
                not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]
            )
            timed_out = bars_held >= hold_max

            if hit_target or below_sma or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_target = np.nan
        else:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                entry_target = target_vals[i]

    entries = entries & (~exits)

    return entries, exits