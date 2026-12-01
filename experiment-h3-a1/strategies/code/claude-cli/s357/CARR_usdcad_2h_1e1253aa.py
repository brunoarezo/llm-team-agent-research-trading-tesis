import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (80, 300, "int"),
    "pullback_len": (5, 30, "int"),
    "pullback_k": (0.2, 2.5, "float"),
    "atr_len": (5, 30, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, trend_len, pullback_len, pullback_k, atr_len, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_len).mean()

    pullback_mean = close.rolling(pullback_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    close_trend_ago = close.shift(trend_len)

    lower_band = pullback_mean - pullback_k * atr

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["pullback_mean"] = pullback_mean
    out["atr"] = atr
    out["lower_band"] = lower_band
    out["close_trend_ago"] = close_trend_ago
    return out


def generate_signals(df, trend_len, pullback_len, pullback_k, atr_len, hold_max):
    close = df["close"]
    ind = indicators(df, trend_len, pullback_len, pullback_k, atr_len, hold_max)

    uptrend = close > ind["sma_trend"]
    carry_positive = close > ind["close_trend_ago"]
    pullback_contained = close < ind["lower_band"]

    raw_entry = uptrend & carry_positive & pullback_contained
    raw_exit_resolved = close > ind["pullback_mean"]
    raw_exit_broken = close < ind["sma_trend"]

    valid = ind["sma_trend"].notna() & ind["pullback_mean"].notna() & ind["atr"].notna() & ind["close_trend_ago"].notna()
    raw_entry = raw_entry & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = raw_entry.values
    exit_resolved_vals = raw_exit_resolved.values
    exit_broken_vals = raw_exit_broken.values
    valid_vals = valid.values

    n = len(df)
    for i in range(n):
        if not in_position:
            if valid_vals[i] and entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_resolved_vals[i] or exit_broken_vals[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits