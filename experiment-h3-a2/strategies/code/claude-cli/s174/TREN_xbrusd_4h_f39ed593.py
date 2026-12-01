import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_n": (20, 80, "int"),
    "sma_n": (5, 25, "int"),
}


def indicators(df, lookback_n, sma_n):
    close = df["close"]

    cum_return = close.pct_change(lookback_n)
    sma = close.rolling(sma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["cum_return"] = cum_return
    out["sma"] = sma
    out["close_above_sma"] = close - sma
    return out


def generate_signals(df, lookback_n, sma_n):
    ind = indicators(df, lookback_n, sma_n)

    cum_return_positive = ind["cum_return"] > 0
    above_sma = ind["close_above_sma"] > 0
    below_sma = ind["close_above_sma"] < 0
    cum_return_negative = ind["cum_return"] < 0

    entries = cum_return_positive & above_sma
    exits = cum_return_negative | below_sma

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits