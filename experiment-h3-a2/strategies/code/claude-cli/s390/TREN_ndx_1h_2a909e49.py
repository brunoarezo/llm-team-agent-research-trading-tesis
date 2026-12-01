import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_period": (5, 30, "int"),
    "slow_period": (20, 80, "int"),
    "slope_bars": (2, 10, "int"),
    "trail_bars": (5, 40, "int"),
}


def indicators(df, fast_period, slow_period, slope_bars, trail_bars):
    close = df["close"]

    fast_ma = close.rolling(fast_period).mean()
    slow_ma = close.rolling(slow_period).mean()

    slow_ma_diff = slow_ma.diff()
    positive_slope_count = (slow_ma_diff > 0).rolling(slope_bars).sum()
    sustained_slope = positive_slope_count >= slope_bars

    trail_low = close.shift(1).rolling(trail_bars).min()

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["slow_ma_diff"] = slow_ma_diff
    out["sustained_slope"] = sustained_slope
    out["trail_low"] = trail_low
    return out


def generate_signals(df, fast_period, slow_period, slope_bars, trail_bars):
    close = df["close"]
    ind = indicators(df, fast_period, slow_period, slope_bars, trail_bars)

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    sustained_slope = ind["sustained_slope"]
    trail_low = ind["trail_low"]

    entries = (
        (close > fast_ma)
        & (fast_ma > slow_ma)
        & sustained_slope
    ).fillna(False)

    exits = (
        (close < fast_ma)
        | (close < trail_low)
    ).fillna(False)

    return entries, exits