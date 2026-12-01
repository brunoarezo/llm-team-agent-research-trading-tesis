import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_ma": (30, 120, "int"),
    "slope_lookback": (5, 30, "int"),
    "pullback_bars": (3, 15, "int"),
    "retrace_frac": (0.3, 0.8, "float"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, trend_ma, slope_lookback, pullback_bars, retrace_frac, hold_bars):
    close = df["close"]

    sma_trend = close.rolling(trend_ma).mean()
    sma_trend_shifted = sma_trend.shift(slope_lookback)
    slope = sma_trend - sma_trend_shifted

    swing_window = max(int(trend_ma / 4), 2)
    rolling_high = close.rolling(swing_window).max()

    denom = (rolling_high - sma_trend).replace(0, np.nan)
    retrace_pct = (rolling_high - close) / denom

    pullback_low = close.rolling(pullback_bars).min()
    close_pullback_bars_ago = close.shift(pullback_bars)

    prev_high = df["high"].shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["slope"] = slope
    out["rolling_high"] = rolling_high
    out["retrace_pct"] = retrace_pct
    out["pullback_low"] = pullback_low
    out["close_pullback_bars_ago"] = close_pullback_bars_ago
    out["prev_high"] = prev_high

    return out


def generate_signals(df, trend_ma, slope_lookback, pullback_bars, retrace_frac, hold_bars):
    close = df["close"]
    ind = indicators(df, trend_ma, slope_lookback, pullback_bars, retrace_frac, hold_bars)

    is_uptrend = (close > ind["sma_trend"]) & (ind["slope"] > 0)

    pullback_occurred = ind["pullback_low"] < ind["close_pullback_bars_ago"]

    shallow_retrace = (
        (ind["retrace_pct"] >= 0.0)
        & (ind["retrace_pct"] <= retrace_frac)
        & ind["retrace_pct"].notna()
    )

    above_trend_ma = close >= ind["sma_trend"]

    resumption_confirmed = close > ind["prev_high"]

    entries = (
        is_uptrend
        & pullback_occurred
        & shallow_retrace
        & above_trend_ma
        & resumption_confirmed
    ).fillna(False)

    n = len(df)
    entry_idx = np.where(entries.values)[0]

    exits = pd.Series(False, index=df.index)

    below_trend_ma_cross = close < ind["sma_trend"]

    for i in entry_idx:
        target_level = ind["rolling_high"].iloc[i]
        max_exit_idx = min(i + hold_bars, n - 1)

        exit_idx = max_exit_idx

        for j in range(i + 1, max_exit_idx + 1):
            if bool(below_trend_ma_cross.iloc[j]) or bool(close.iloc[j] > target_level):
                exit_idx = j
                break

        exits.iloc[exit_idx] = True

    return entries, exits