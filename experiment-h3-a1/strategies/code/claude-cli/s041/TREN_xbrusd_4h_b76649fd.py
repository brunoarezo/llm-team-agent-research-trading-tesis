import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_range": (10, 60, "int"),
    "n_atr": (5, 30, "int"),
    "k_break": (0.1, 2.0, "float"),
    "k_trail": (1.0, 6.0, "float"),
    "n_trend": (50, 150, "int"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / n_atr, min_periods=n_atr, adjust=False).mean()


def indicators(df, n_range, n_atr, k_break, k_trail, n_trend):
    atr = _atr(df, n_atr)

    prev_high_max = df["high"].shift(1).rolling(window=n_range, min_periods=n_range).max()
    breakout_level = prev_high_max + k_break * atr

    sma_trend = df["close"].rolling(window=n_trend, min_periods=n_trend).mean()

    running_high = df["high"].cummax().shift(1)
    trail_level = running_high - k_trail * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prev_high_max"] = prev_high_max
    out["breakout_level"] = breakout_level
    out["sma_trend"] = sma_trend
    out["running_high"] = running_high
    out["trail_level"] = trail_level
    return out


def generate_signals(df, n_range, n_atr, k_break, k_trail, n_trend):
    ind = indicators(df, n_range, n_atr, k_break, k_trail, n_trend)

    entries = (df["close"] > ind["breakout_level"]) & (df["close"] > ind["sma_trend"])
    entries = entries.fillna(False)

    exits = (df["close"] < ind["trail_level"]) | (df["close"] < ind["sma_trend"])
    exits = exits.fillna(False)

    return entries, exits