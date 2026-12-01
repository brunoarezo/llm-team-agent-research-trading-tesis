import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entry": (30, 90, "int"),
    "m_filter": (60, 200, "int"),
    "n_exit": (10, 40, "int"),
}


def indicators(df, n_entry, m_filter, n_exit):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.shift(1).rolling(window=n_entry, min_periods=n_entry).max()
    donchian_low_exit = low.shift(1).rolling(window=n_exit, min_periods=n_exit).min()
    sma_filter = close.rolling(window=m_filter, min_periods=m_filter).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_filter"] = sma_filter
    out["close"] = close
    return out


def generate_signals(df, n_entry, m_filter, n_exit):
    ind = indicators(df, n_entry, m_filter, n_exit)
    close = ind["close"]

    entries = (close > ind["donchian_high_entry"]) & (close > ind["sma_filter"])
    exits = (close < ind["donchian_low_exit"]) | (close < ind["sma_filter"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits