import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (20, 80, "int"),
    "exit_n": (8, 30, "int"),
    "vol_mult": (1.0, 2.5, "float"),
    "trend_n": (30, 150, "int"),
    "vol_avg_n": (20, 80, "int"),
}


def indicators(df, entry_n, exit_n, vol_mult, trend_n, vol_avg_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    entry_channel = high.shift(1).rolling(entry_n).max()
    exit_channel = low.shift(1).rolling(exit_n).min()
    vol_avg = volume.rolling(vol_avg_n).mean()
    trend_ma = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["entry_channel"] = entry_channel
    out["exit_channel"] = exit_channel
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = volume / vol_avg
    out["trend_ma"] = trend_ma
    return out


def generate_signals(df, entry_n, exit_n, vol_mult, trend_n, vol_avg_n):
    ind = indicators(df, entry_n, exit_n, vol_mult, trend_n, vol_avg_n)
    close = df["close"]

    breakout = close > ind["entry_channel"]
    volume_confirm = ind["vol_ratio"] > vol_mult
    trend_filter = close > ind["trend_ma"]

    entries = breakout & volume_confirm & trend_filter
    exits = close < ind["exit_channel"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits