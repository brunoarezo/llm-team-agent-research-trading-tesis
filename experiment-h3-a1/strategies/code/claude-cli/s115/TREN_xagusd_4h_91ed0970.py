import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (30, 90, "int"),
    "exit_n": (10, 40, "int"),
    "trend_n": (30, 150, "int"),
    "gap_cap": (0.01, 0.08, "float"),
}


def indicators(df, don_n, exit_n, trend_n, gap_cap):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    entry_channel_high = high.shift(1).rolling(don_n).max()
    exit_channel_low = low.shift(1).rolling(exit_n).min()
    trend_ma = close.rolling(trend_n).mean()
    gap_limit = entry_channel_high * (1.0 + gap_cap)

    out = pd.DataFrame(index=df.index)
    out["entry_channel_high"] = entry_channel_high
    out["exit_channel_low"] = exit_channel_low
    out["trend_ma"] = trend_ma
    out["gap_limit"] = gap_limit
    out["close"] = close
    return out


def generate_signals(df, don_n, exit_n, trend_n, gap_cap):
    ind = indicators(df, don_n, exit_n, trend_n, gap_cap)
    close = ind["close"]

    breakout = close > ind["entry_channel_high"]
    trend_ok = close > ind["trend_ma"]
    not_overextended = close <= ind["gap_limit"]

    entries = breakout & trend_ok & not_overextended
    entries = entries.fillna(False)

    exit_break = close < ind["exit_channel_low"]
    trend_fail = close < ind["trend_ma"]

    exits = exit_break | trend_fail
    exits = exits.fillna(False)

    return entries, exits