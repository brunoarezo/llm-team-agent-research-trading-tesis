import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (20, 100, "int"),
    "exit_n": (5, 40, "int"),
    "trend_n": (30, 150, "int"),
}


def indicators(df, entry_n, exit_n, trend_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prior_high_max = high.shift(1).rolling(window=entry_n, min_periods=entry_n).max()
    prior_low_min = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()
    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_high_max"] = prior_high_max
    out["prior_low_min"] = prior_low_min
    out["trend_ma"] = trend_ma
    out["close"] = close
    return out


def generate_signals(df, entry_n, exit_n, trend_n):
    ind = indicators(df, entry_n, exit_n, trend_n)
    close = ind["close"]

    entries = (close > ind["prior_high_max"]) & (close > ind["trend_ma"])
    exits = (close < ind["prior_low_min"]) | (close < ind["trend_ma"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits