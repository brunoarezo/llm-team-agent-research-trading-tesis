import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (10, 60, "int"),
    "n_ma": (20, 120, "int"),
    "n_exit": (5, 40, "int"),
}


def indicators(df, n_break, n_ma, n_exit):
    close = df["close"]

    highest_break = close.shift(1).rolling(window=n_break).max()
    lowest_exit = close.shift(1).rolling(window=n_exit).min()
    ma = close.rolling(window=n_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["highest_break"] = highest_break
    out["lowest_exit"] = lowest_exit
    out["ma"] = ma
    out["close"] = close
    return out


def generate_signals(df, n_break, n_ma, n_exit):
    ind = indicators(df, n_break, n_ma, n_exit)

    close = ind["close"]
    highest_break = ind["highest_break"]
    lowest_exit = ind["lowest_exit"]
    ma = ind["ma"]

    entries = (close > highest_break) & (close > ma)
    exits = (close < lowest_exit) | (close < ma)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits