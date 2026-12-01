import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mom": (10, 90, "int"),
    "n_ma": (10, 100, "int"),
    "dd_max": (0.03, 0.25, "float"),
}


def indicators(df, n_mom, n_ma, dd_max):
    close = df["close"]

    ret_n = close / close.shift(n_mom) - 1
    ma_n = close.rolling(n_ma).mean()
    max_n = close.rolling(n_mom).max()
    dd_from_max = (max_n - close) / max_n

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["ma_n"] = ma_n
    out["max_n"] = max_n
    out["dd_from_max"] = dd_from_max
    out["dd_max"] = dd_max
    return out


def generate_signals(df, n_mom, n_ma, dd_max):
    close = df["close"]

    ret_n = close / close.shift(n_mom) - 1
    ma_n = close.rolling(n_ma).mean()
    max_n = close.rolling(n_mom).max()
    dd_from_max = (max_n - close) / max_n

    valid = ret_n.notna() & ma_n.notna() & dd_from_max.notna()

    entries = valid & (ret_n > 0) & (close > ma_n) & (dd_from_max < dd_max)
    exits = valid & ((ret_n <= 0) | (close < ma_n))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits