import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "pull_n": (3, 20, "int"),
    "pull_max": (0.3, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "exit_n": (3, 30, "int"),
}


def indicators(df, don_n, pull_n, pull_max, atr_n, exit_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    donchian_high = high.shift(1).rolling(don_n, min_periods=don_n).max()

    pullback_low = low.rolling(pull_n, min_periods=pull_n).min()
    pullback_depth = (donchian_high - pullback_low) / atr.replace(0, np.nan)

    vol_recent = volume.rolling(pull_n, min_periods=pull_n).mean()
    vol_baseline = volume.rolling(don_n, min_periods=don_n).mean()

    exit_low = low.shift(1).rolling(exit_n, min_periods=exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["donchian_high"] = donchian_high
    out["pullback_low"] = pullback_low
    out["pullback_depth"] = pullback_depth
    out["vol_recent"] = vol_recent
    out["vol_baseline"] = vol_baseline
    out["exit_low"] = exit_low
    return out


def generate_signals(df, don_n, pull_n, pull_max, atr_n, exit_n):
    ind = indicators(df, don_n, pull_n, pull_max, atr_n, exit_n)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    shallow_pullback = ind["pullback_depth"] < pull_max
    decreasing_activity = ind["vol_recent"] < ind["vol_baseline"]

    entries = breakout & shallow_pullback & decreasing_activity
    entries = entries.fillna(False)

    exits = close < ind["exit_low"]
    exits = exits.fillna(False)

    return entries, exits