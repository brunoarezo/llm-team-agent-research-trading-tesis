import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_slow": (20, 100, "int"),
    "n_fast": (5, 25, "int"),
    "slope_n": (2, 10, "int"),
    "pull_n": (3, 15, "int"),
}


def indicators(df, n_slow, n_fast, slope_n, pull_n):
    close = df["close"]

    sma_slow = close.rolling(n_slow).mean()
    sma_fast = close.rolling(n_fast).mean()

    slope_up = sma_slow.diff() > 0
    slope_up_count = slope_up.rolling(slope_n).sum()
    uptrend = (slope_up_count == slope_n) & (close > sma_slow)

    close_pull_ago = close.shift(pull_n)
    pulled_back = close < close_pull_ago
    above_fast = close > sma_fast

    shallow_pullback = pulled_back & above_fast

    prior_high = close.shift(1).rolling(pull_n).max()

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["uptrend"] = uptrend.astype(float)
    out["shallow_pullback"] = shallow_pullback.astype(float)
    out["prior_high"] = prior_high
    return out


def generate_signals(df, n_slow, n_fast, slope_n, pull_n):
    close = df["close"]

    sma_slow = close.rolling(n_slow).mean()
    sma_fast = close.rolling(n_fast).mean()

    slope_up = sma_slow.diff() > 0
    slope_up_count = slope_up.rolling(slope_n).sum()
    uptrend = (slope_up_count == slope_n) & (close > sma_slow)

    close_pull_ago = close.shift(pull_n)
    pulled_back = close < close_pull_ago
    above_fast = close > sma_fast

    entries = (uptrend & pulled_back & above_fast).fillna(False)

    prior_high = close.shift(1).rolling(pull_n).max()
    target_hit = close > prior_high
    trend_invalid = close < sma_slow

    exits = (target_hit | trend_invalid).fillna(False)

    return entries, exits