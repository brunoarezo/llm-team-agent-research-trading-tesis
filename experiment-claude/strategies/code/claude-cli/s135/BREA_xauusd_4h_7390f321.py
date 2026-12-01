import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (15, 45, "int"),
    "exit_n": (5, 20, "int"),
    "trend_n": (30, 120, "int"),
    "trend_slope": (5, 30, "int"),
}


def indicators(df, entry_n, exit_n, trend_n, trend_slope):
    close = df["close"]

    entry_channel = close.shift(1).rolling(entry_n).max()
    exit_channel = close.shift(1).rolling(exit_n).min()

    trend_ma = close.rolling(trend_n).mean()
    trend_ma_ref = trend_ma.shift(trend_slope)

    out = pd.DataFrame(index=df.index)
    out["entry_channel"] = entry_channel
    out["exit_channel"] = exit_channel
    out["trend_ma"] = trend_ma
    out["trend_ma_ref"] = trend_ma_ref
    out["trend_positive"] = trend_ma > trend_ma_ref
    return out


def generate_signals(df, entry_n, exit_n, trend_n, trend_slope):
    ind = indicators(df, entry_n, exit_n, trend_n, trend_slope)
    close = df["close"]

    entries = (close > ind["entry_channel"]) & ind["trend_positive"]
    exits = close < ind["exit_channel"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits