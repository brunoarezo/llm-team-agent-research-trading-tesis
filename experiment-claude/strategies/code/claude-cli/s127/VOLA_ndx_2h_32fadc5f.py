import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (15, 45, "int"),
    "trend_n": (30, 120, "int"),
    "break_mult": (0.8, 2.0, "float"),
    "exit_n": (5, 25, "int"),
}


def indicators(df, don_n, trend_n, break_mult, exit_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)

    donchian_high = high.shift(1).rolling(don_n).max()
    donchian_low_exit = low.shift(1).rolling(exit_n).min()

    trend_ma = close.rolling(trend_n).mean()

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean()

    breakout_strength = tr / atr20

    out = pd.DataFrame({
        "donchian_high": donchian_high,
        "donchian_low_exit": donchian_low_exit,
        "trend_ma": trend_ma,
        "atr20": atr20,
        "true_range": tr,
        "breakout_strength": breakout_strength,
        "break_mult_threshold": pd.Series(break_mult, index=df.index),
    })
    return out


def generate_signals(df, don_n, trend_n, break_mult, exit_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)

    donchian_high = high.shift(1).rolling(don_n).max()
    donchian_low_exit = low.shift(1).rolling(exit_n).min()

    trend_ma = close.rolling(trend_n).mean()

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean()

    breakout_condition = close > donchian_high
    trend_condition = close > trend_ma
    expansion_condition = tr >= break_mult * atr20

    entries = breakout_condition & trend_condition & expansion_condition
    entries = entries.fillna(False)

    exit_channel = close < donchian_low_exit
    exit_trend = close < trend_ma

    exits = exit_channel | exit_trend
    exits = exits.fillna(False)

    return entries, exits