import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),
    "slow_n": (30, 100, "int"),
    "atr_n": (7, 30, "int"),
    "vol_median_n": (100, 300, "int"),
    "exit_bars": (1, 5, "int"),
}


def indicators(df, fast_n, slow_n, atr_n, vol_median_n, exit_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(fast_n).mean()
    sma_slow = close.rolling(slow_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    atr_ratio = atr / close
    atr_ratio_median = atr_ratio.rolling(vol_median_n).median()

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["atr"] = atr
    out["atr_ratio"] = atr_ratio
    out["atr_ratio_median"] = atr_ratio_median

    return out


def generate_signals(df, fast_n, slow_n, atr_n, vol_median_n, exit_bars):
    close = df["close"]
    ind = indicators(df, fast_n, slow_n, atr_n, vol_median_n, exit_bars)

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    atr_ratio = ind["atr_ratio"]
    atr_ratio_median = ind["atr_ratio_median"]

    above_fast = close > sma_fast
    was_below_fast = close.shift(1) <= sma_fast.shift(1)
    fast_cross_up = above_fast & was_below_fast

    fast_above_slow = sma_fast > sma_slow
    fast_cross_up_slow = fast_above_slow & (sma_fast.shift(1) <= sma_slow.shift(1))

    trend_setup = fast_cross_up_slow | (fast_above_slow & fast_cross_up)

    price_above_slow = close > sma_slow
    low_vol = atr_ratio < atr_ratio_median

    entries = trend_setup & price_above_slow & low_vol
    entries = entries.fillna(False)

    below_fast = close < sma_fast
    below_fast_streak = below_fast.groupby(
        (below_fast != below_fast.shift(1)).cumsum()
    ).cumsum()
    exit_by_fast_streak = below_fast_streak >= exit_bars

    exit_by_slow = close < sma_slow

    exits = (exit_by_fast_streak | exit_by_slow).fillna(False)

    return entries, exits