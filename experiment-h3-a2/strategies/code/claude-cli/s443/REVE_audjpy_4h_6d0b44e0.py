import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_window": (3, 24, "int"),
    "drop_mult": (1.0, 4.0, "float"),
    "atr_window": (20, 90, "int"),
    "trend_window": (200, 1000, "int"),
    "exit_lookback": (4, 24, "int"),
}


def indicators(df, drop_window, drop_mult, atr_window, trend_window, exit_lookback):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    drop_raw = close.shift(drop_window) - close
    drop_in_atr = drop_raw / atr

    sma_trend = close.rolling(trend_window, min_periods=trend_window).mean()

    exit_level = close.shift(1).rolling(exit_lookback, min_periods=exit_lookback).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["drop_in_atr"] = drop_in_atr
    out["sma_trend"] = sma_trend
    out["exit_level"] = exit_level
    return out


def generate_signals(df, drop_window, drop_mult, atr_window, trend_window, exit_lookback):
    ind = indicators(df, drop_window, drop_mult, atr_window, trend_window, exit_lookback)
    close = df["close"]

    valid = ind["atr"].notna() & ind["sma_trend"].notna()

    entries = valid & (ind["drop_in_atr"] >= drop_mult) & (close > ind["sma_trend"])

    exits_valid = ind["exit_level"].notna() & ind["sma_trend"].notna()
    exits = exits_valid & ((close >= ind["exit_level"]) | (close < ind["sma_trend"]))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits