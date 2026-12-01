import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (30, 150, "int"),
    "lookback": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "pull_min": (0.2, 1.5, "float"),
    "pull_max": (1.5, 4.0, "float"),
}


def indicators(df, ma_long, lookback, atr_n, pull_min, pull_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_long = close.rolling(ma_long).mean()
    sma_long_ref = sma_long.shift(ma_long)

    roll_high = high.rolling(lookback).max()
    prev_roll_high = roll_high.shift(1)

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

    pullback_atr = (prev_roll_high - close) / atr

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["sma_long_ref"] = sma_long_ref
    out["roll_high_prev"] = prev_roll_high
    out["atr"] = atr
    out["pullback_atr"] = pullback_atr
    return out


def generate_signals(df, ma_long, lookback, atr_n, pull_min, pull_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, ma_long, lookback, atr_n, pull_min, pull_max)

    uptrend_regime = (ind["sma_long"] > ind["sma_long_ref"]) & (close > ind["sma_long"])
    shallow_pullback = (ind["pullback_atr"] >= pull_min) & (ind["pullback_atr"] <= pull_max)
    resumption_bar = close > open_

    entries = uptrend_regime & shallow_pullback & resumption_bar
    entries = entries.fillna(False)

    target_hit = close > ind["roll_high_prev"]
    regime_invalid = close < ind["sma_long"]

    exits = (target_hit | regime_invalid).fillna(False)

    return entries, exits