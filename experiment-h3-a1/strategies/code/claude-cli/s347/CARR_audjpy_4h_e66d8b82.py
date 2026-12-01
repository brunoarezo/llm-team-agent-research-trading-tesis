import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (20, 100, "int"),
    "slope_lag": (5, 30, "int"),
    "pullback_len": (5, 25, "int"),
    "pullback_atr": (0.3, 2.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, trend_len, slope_lag, pullback_len, pullback_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sma_trend = close.rolling(trend_len).mean()
    sma_trend_lagged = sma_trend.shift(slope_lag)
    slope = sma_trend - sma_trend_lagged

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    rolling_high = high.rolling(pullback_len).max()
    rolling_low = low.rolling(pullback_len).min()

    pullback_depth = rolling_high - close
    pullback_threshold = pullback_atr * atr

    above_trend = close > sma_trend
    positive_slope = slope > 0
    carry_drift = above_trend & positive_slope

    shallow_pullback = pullback_depth >= pullback_threshold
    not_broken = rolling_low > sma_trend

    exhaustion = (close > open_) | (close > prev_close)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_lagged"] = sma_trend_lagged
    out["slope"] = slope
    out["atr"] = atr
    out["rolling_high"] = rolling_high
    out["rolling_low"] = rolling_low
    out["pullback_depth"] = pullback_depth
    out["pullback_threshold"] = pullback_threshold
    out["carry_drift"] = carry_drift.astype(float)
    out["shallow_pullback"] = shallow_pullback.astype(float)
    out["not_broken"] = not_broken.astype(float)
    out["exhaustion"] = exhaustion.astype(float)
    return out


def generate_signals(df, trend_len, slope_lag, pullback_len, pullback_atr, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, trend_len, slope_lag, pullback_len, pullback_atr, hold_max)

    carry_drift = ind["carry_drift"] > 0.5
    shallow_pullback = ind["shallow_pullback"] > 0.5
    not_broken = ind["not_broken"] > 0.5
    exhaustion = ind["exhaustion"] > 0.5
    sma_trend = ind["sma_trend"]
    rolling_high = ind["rolling_high"]

    setup = carry_drift & shallow_pullback & not_broken & exhaustion
    setup = setup.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_target = np.nan

    valid_start = max(trend_len + slope_lag, pullback_len, 14)

    for i in range(n):
        if i < valid_start + 1:
            continue

        if not in_position:
            # setup confirmed on bar i (closed), entry occurs at open of bar i+1
            if setup.iloc[i]:
                if i + 1 < n:
                    entries.iloc[i + 1] = True
                    in_position = True
                    entry_idx = i + 1
                    entry_target = rolling_high.iloc[i]
        else:
            bars_held = i - entry_idx
            cond_target = close.iloc[i] > entry_target if not np.isnan(entry_target) else False
            cond_break = close.iloc[i] < sma_trend.iloc[i] if not np.isnan(sma_trend.iloc[i]) else False
            cond_time = bars_held >= hold_max

            if cond_target or cond_break or cond_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_target = np.nan

    return entries, exits