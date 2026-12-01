import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (2, 12, "int"),
    "x": (1.0, 4.0, "float"),
    "n": (20, 120, "int"),
    "m": (30, 150, "int"),
    "short": (3, 20, "int"),
    "h": (4, 40, "int"),
}


def indicators(df, k, x, n, m, short, h):
    close = df["close"]

    ret_1 = close.pct_change()
    cum_ret_k = close.pct_change(k)
    vol_n = ret_1.rolling(n).std()

    threshold = -x * vol_n

    sma_long = close.rolling(m).mean()
    sma_short = close.rolling(short).mean()

    out = pd.DataFrame(index=df.index)
    out["cum_ret_k"] = cum_ret_k
    out["vol_n"] = vol_n
    out["threshold"] = threshold
    out["sma_long"] = sma_long
    out["sma_short"] = sma_short
    out["close"] = close
    return out


def generate_signals(df, k, x, n, m, short, h):
    ind = indicators(df, k, x, n, m, short, h)
    close = df["close"]

    oversold = ind["cum_ret_k"] < ind["threshold"]
    above_long_sma = close > ind["sma_long"]

    entries = (oversold & above_long_sma).fillna(False)

    recovered = close > ind["sma_short"]

    entry_idx = pd.Series(np.arange(len(df)), index=df.index)
    bars_since_entry = pd.Series(np.nan, index=df.index)

    last_entry_pos = None
    for i, is_entry in enumerate(entries.values):
        if is_entry:
            last_entry_pos = i
        if last_entry_pos is not None:
            bars_since_entry.iloc[i] = i - last_entry_pos

    time_exit = bars_since_entry >= h

    exits = (recovered | time_exit).fillna(False)
    exits = exits & entries.cumsum().gt(0)

    return entries, exits