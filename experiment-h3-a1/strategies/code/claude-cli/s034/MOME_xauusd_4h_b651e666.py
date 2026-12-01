import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (10, 60, "int"),
    "n_slow": (10, 80, "int"),
    "n_exit": (5, 40, "int"),
}


def indicators(df, n_break, n_slow, n_exit):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Rango de ruptura calculado sobre las n_break barras PREVIAS (excluye la actual)
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    rolling_high_n = prev_high.rolling(window=n_break, min_periods=n_break).max()
    rolling_low_n = prev_low.rolling(window=n_break, min_periods=n_break).min()

    sma_slow = close.rolling(window=n_slow, min_periods=n_slow).mean()
    sma_exit = close.rolling(window=n_exit, min_periods=n_exit).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_high_n"] = rolling_high_n
    out["rolling_low_n"] = rolling_low_n
    out["sma_slow"] = sma_slow
    out["sma_exit"] = sma_exit
    out["close"] = close
    return out


def generate_signals(df, n_break, n_slow, n_exit):
    ind = indicators(df, n_break, n_slow, n_exit)
    close = df["close"]

    entries = (close > ind["rolling_high_n"]) & (close > ind["sma_slow"])
    exits = (close < ind["sma_exit"]) | (close < ind["rolling_low_n"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits