import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_channel": (30, 80, "int"),
    "exit_channel": (10, 40, "int"),
    "trend_ma": (20, 100, "int"),
}


def indicators(df, entry_channel, exit_channel, trend_ma):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high_entry = high.shift(1).rolling(entry_channel).max()
    donchian_low_exit = low.shift(1).rolling(exit_channel).min()
    trend_sma = close.rolling(trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high_entry
    out["donchian_low_exit"] = donchian_low_exit
    out["trend_sma"] = trend_sma
    return out


def generate_signals(df, entry_channel, exit_channel, trend_ma):
    ind = indicators(df, entry_channel, exit_channel, trend_ma)
    close = df["close"]

    entries = (close > ind["donchian_high_entry"]) & (close > ind["trend_sma"])
    exits = (close < ind["donchian_low_exit"]) | (close < ind["trend_sma"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits