import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (10, 60, "int"),
    "p": (2, 15, "int"),
    "q": (2, 20, "int"),
}


def indicators(df, N, p, q):
    close = df["close"]

    ma = close.rolling(window=N, min_periods=N).mean()
    ma_slope = ma - ma.shift(q)

    close_above_ma = (close > ma).astype(float)
    persist_count = close_above_ma.rolling(window=p, min_periods=p).sum()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_slope"] = ma_slope
    out["close_above_ma"] = close_above_ma
    out["persist_count"] = persist_count

    return out


def generate_signals(df, N, p, q):
    ind = indicators(df, N, p, q)

    close = df["close"]
    ma = ind["ma"]
    ma_slope = ind["ma_slope"]
    persist_count = ind["persist_count"]

    persistence_ok = persist_count >= p
    slope_positive = ma_slope > 0

    entries = persistence_ok & slope_positive
    entries = entries.fillna(False)

    exits = (close < ma) | (ma_slope < 0)
    exits = exits.fillna(False)

    return entries, exits