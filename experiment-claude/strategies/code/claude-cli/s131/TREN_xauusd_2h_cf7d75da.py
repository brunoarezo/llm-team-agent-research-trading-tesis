import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "fast": (5, 30, "int"),
    "slow": (20, 80, "int"),
    "slope_n": (3, 20, "int"),
    "atr_period": (7, 28, "int"),
    "atr_mult": (1.0, 4.0, "float"),
}


def indicators(df, fast, slow, slope_n, atr_period, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast_ma = close.rolling(window=fast, min_periods=fast).mean()
    slow_ma = close.rolling(window=slow, min_periods=slow).mean()

    slow_ma_prev = slow_ma.shift(slope_n)
    slow_ma_slope = slow_ma - slow_ma_prev

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    stop_line = slow_ma - atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["slow_ma_slope"] = slow_ma_slope
    out["atr"] = atr
    out["stop_line"] = stop_line
    return out


def generate_signals(df, fast, slow, slope_n, atr_period, atr_mult):
    close = df["close"]

    ind = indicators(df, fast, slow, slope_n, atr_period, atr_mult)
    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    slow_ma_slope = ind["slow_ma_slope"]
    stop_line = ind["stop_line"]

    fast_prev = fast_ma.shift(1)
    slow_prev = slow_ma.shift(1)

    cross_up = (fast_prev <= slow_prev) & (fast_ma > slow_ma)
    cross_down = (fast_prev >= slow_prev) & (fast_ma < slow_ma)

    valid = fast_ma.notna() & slow_ma.notna() & slow_ma_slope.notna()

    entries = valid & cross_up & (close > slow_ma) & (slow_ma_slope > 0)

    exit_cross = valid & cross_down
    exit_stop = stop_line.notna() & (close < stop_line)
    exits = exit_cross | exit_stop

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits