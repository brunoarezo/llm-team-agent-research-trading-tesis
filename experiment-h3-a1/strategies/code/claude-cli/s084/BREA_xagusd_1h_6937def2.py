import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (20, 80, "int"),
    "atr_ratio": (0.5, 1.1, "float"),
    "atr_fast": (10, 30, "int"),
    "atr_slow": (60, 150, "int"),
    "exit_n": (5, 30, "int"),
}


def indicators(df, don_n, atr_ratio, atr_fast, atr_slow, exit_n):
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

    atr_fast_series = tr.rolling(atr_fast).mean()
    atr_slow_series = tr.rolling(atr_slow).mean()

    donchian_high = high.rolling(don_n).max().shift(1)
    donchian_low_exit = low.rolling(exit_n).min().shift(1)

    atr_ratio_series = atr_fast_series / atr_slow_series
    compressed = atr_ratio_series.shift(1) < atr_ratio

    out = pd.DataFrame(index=df.index)
    out["atr_fast"] = atr_fast_series
    out["atr_slow"] = atr_slow_series
    out["atr_ratio"] = atr_ratio_series
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["compressed"] = compressed.astype(float)
    return out


def generate_signals(df, don_n, atr_ratio, atr_fast, atr_slow, exit_n):
    close = df["close"]
    ind = indicators(df, don_n, atr_ratio, atr_fast, atr_slow, exit_n)

    breakout = close > ind["donchian_high"]
    entries = (breakout & (ind["compressed"] > 0)).fillna(False)

    exit_break = close < ind["donchian_low_exit"]
    exits = exit_break.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits