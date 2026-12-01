import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_lookback": (20, 90, "int"),
    "exit_lookback": (6, 25, "int"),
    "atr_window": (10, 70, "int"),
    "expansion_mult": (0.8, 2.5, "float"),
}


def indicators(df, entry_lookback, exit_lookback, atr_window, expansion_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean().shift(1)

    upper_channel = high.rolling(window=entry_lookback, min_periods=entry_lookback).max().shift(1)
    lower_channel = low.rolling(window=exit_lookback, min_periods=exit_lookback).min().shift(1)

    expansion_ratio = tr / atr

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["expansion_ratio"] = expansion_ratio
    out["expansion_threshold"] = expansion_mult
    return out


def generate_signals(df, entry_lookback, exit_lookback, atr_window, expansion_mult):
    ind = indicators(df, entry_lookback, exit_lookback, atr_window, expansion_mult)
    close = df["close"]

    breakout = close > ind["upper_channel"]
    expansion = ind["true_range"] >= (expansion_mult * ind["atr"])

    entries = (breakout & expansion).fillna(False)
    exits = (close < ind["lower_channel"]).fillna(False)

    return entries, exits