import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (30, 220, "int"),
    "breakout_len": (5, 40, "int"),
    "atr_len": (8, 40, "int"),
    "vol_window": (60, 350, "int"),
    "trail_len": (5, 30, "int"),
}


def indicators(df, trend_len, breakout_len, atr_len, vol_window, trail_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_len, min_periods=atr_len, adjust=False).mean()
    atr_norm = atr / close

    atr_norm_median = atr_norm.rolling(vol_window, min_periods=vol_window).median()

    highest_close_breakout = close.shift(1).rolling(breakout_len, min_periods=breakout_len).max()
    lowest_close_trail = close.shift(1).rolling(trail_len, min_periods=trail_len).min()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["atr_norm"] = atr_norm
    out["atr_norm_median"] = atr_norm_median
    out["highest_close_breakout"] = highest_close_breakout
    out["lowest_close_trail"] = lowest_close_trail
    return out


def generate_signals(df, trend_len, breakout_len, atr_len, vol_window, trail_len):
    close = df["close"]
    ind = indicators(df, trend_len, breakout_len, atr_len, vol_window, trail_len)

    trend_up = close > ind["sma_trend"]
    new_high = close >= ind["highest_close_breakout"]
    low_vol = ind["atr_norm"] < ind["atr_norm_median"]

    entries = trend_up & new_high & low_vol
    entries = entries.fillna(False)

    exit_trail = close < ind["lowest_close_trail"]
    exit_trend = close < ind["sma_trend"]
    exits = exit_trail | exit_trend
    exits = exits.fillna(False)

    return entries, exits