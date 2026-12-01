import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rng": (10, 60, "int"),
    "n_atr": (7, 30, "int"),
    "k_brk": (0.1, 2.0, "float"),
    "n_trend": (30, 200, "int"),
}


def indicators(df, n_rng, n_atr, k_brk, n_trend):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    range_high = high.shift(1).rolling(window=n_rng, min_periods=n_rng).max()
    range_low = low.shift(1).rolling(window=n_rng, min_periods=n_rng).min()

    breakout_level = range_high + k_brk * atr
    sma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["breakout_level"] = breakout_level
    out["sma_trend"] = sma_trend
    out["close"] = close
    return out


def generate_signals(df, n_rng, n_atr, k_brk, n_trend):
    ind = indicators(df, n_rng, n_atr, k_brk, n_trend)

    close = df["close"]

    entries = (close > ind["breakout_level"]) & (close > ind["sma_trend"])
    exits = (close < ind["range_low"]) | (close < ind["sma_trend"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits