import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (20, 250, "int"),
    "pullback_k": (2, 12, "int"),
    "exit_n": (2, 20, "int"),
    "stop_atr": (0.5, 3.5, "float"),
}


def indicators(df, ma_len, pullback_k, exit_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_len, min_periods=ma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(24, min_periods=24).mean()

    rolling_min_close = close.rolling(pullback_k, min_periods=pullback_k).min()
    is_pullback_low = close <= rolling_min_close

    prev_low = low.shift(1)

    rolling_max_high_prev = high.shift(1).rolling(exit_n, min_periods=exit_n).max()

    long_stop_level = sma - stop_atr * atr

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "rolling_min_close": rolling_min_close,
            "is_pullback_low": is_pullback_low.astype(float),
            "prev_low": prev_low,
            "rolling_max_high_prev": rolling_max_high_prev,
            "long_stop_level": long_stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_len, pullback_k, exit_n, stop_atr):
    close = df["close"]
    ind = indicators(df, ma_len, pullback_k, exit_n, stop_atr)

    trend_up = close > ind["sma"]
    pullback = ind["is_pullback_low"] > 0.5
    stabilizing = close > ind["prev_low"]

    entries = (trend_up & pullback & stabilizing).fillna(False)

    exit_breakout = close > ind["rolling_max_high_prev"]
    exit_stop = close < ind["long_stop_level"]

    exits = (exit_breakout | exit_stop).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits