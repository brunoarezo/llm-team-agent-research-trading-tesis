import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_long": (30, 150, "int"),
    "slope_lookback": (5, 40, "int"),
    "pullback_lookback": (5, 30, "int"),
    "atr_fast": (3, 15, "int"),
    "atr_ratio": (0.5, 1.2, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, sma_long, slope_lookback, pullback_lookback, atr_fast, atr_ratio):
    sma = df["close"].rolling(sma_long, min_periods=sma_long).mean()
    sma_shifted = sma.shift(slope_lookback)
    slope_positive = sma > sma_shifted

    roll_max = df["high"].rolling(pullback_lookback, min_periods=pullback_lookback).max()
    roll_min = df["low"].rolling(pullback_lookback, min_periods=pullback_lookback).min()
    roll_range = roll_max - roll_min
    pullback_level = roll_min + 0.5 * roll_range

    tr = _true_range(df)
    atr_fast_val = tr.rolling(atr_fast, min_periods=atr_fast).mean()
    atr_slow_val = tr.rolling(sma_long, min_periods=sma_long).mean()
    atr_contraction_ratio = atr_fast_val / atr_slow_val

    out = pd.DataFrame(index=df.index)
    out["sma_long_val"] = sma
    out["sma_long_shifted"] = sma_shifted
    out["slope_positive"] = slope_positive.astype(float)
    out["roll_max"] = roll_max
    out["roll_min"] = roll_min
    out["pullback_level"] = pullback_level
    out["atr_fast_val"] = atr_fast_val
    out["atr_slow_val"] = atr_slow_val
    out["atr_contraction_ratio"] = atr_contraction_ratio
    out["atr_ratio_threshold"] = atr_ratio

    return out


def generate_signals(df, sma_long, slope_lookback, pullback_lookback, atr_fast, atr_ratio):
    ind = indicators(df, sma_long, slope_lookback, pullback_lookback, atr_fast, atr_ratio)

    close = df["close"]

    trend_up = close > ind["sma_long_val"]
    slope_up = ind["sma_long_val"] > ind["sma_long_shifted"]

    shallow_pullback = (close < ind["roll_max"]) & (close > ind["pullback_level"])
    vol_contracted = ind["atr_contraction_ratio"] < atr_ratio

    valid = ind["sma_long_val"].notna() & ind["sma_long_shifted"].notna() & \
        ind["roll_max"].notna() & ind["roll_min"].notna() & \
        ind["atr_fast_val"].notna() & ind["atr_slow_val"].notna()

    entries = (trend_up & slope_up & shallow_pullback & vol_contracted & valid).fillna(False)

    exit_breakout = close > ind["roll_max"]
    exit_trend_break = close < ind["sma_long_val"]
    exits = (exit_breakout | exit_trend_break).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits