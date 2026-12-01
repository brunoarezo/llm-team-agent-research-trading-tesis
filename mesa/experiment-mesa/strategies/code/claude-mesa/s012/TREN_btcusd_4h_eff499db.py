import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (24, 84, "int"),
    "k_mom": (0.3, 2.2, "float"),
}

def indicators(df, n, k_mom):
    n = int(n)
    close = df["close"]

    R = close / close.shift(n) - 1.0
    sR = R.rolling(window=500, min_periods=500).std()

    out = pd.DataFrame(index=df.index)
    out["R"] = R
    out["sR"] = sR
    out["k_mom"] = k_mom
    return out


def generate_signals(df, n, k_mom):
    n = int(n)
    close = df["close"]
    idx = df.index

    R = close / close.shift(n) - 1.0
    sR = R.rolling(window=500, min_periods=500).std()

    hour = pd.Series(idx, index=idx).apply(lambda t: t.hour)
    valid_hour = hour.isin([4, 8, 12, 16, 20])

    entry_cond = (R > k_mom * sR) & (sR > 0) & valid_hour
    entries = entry_cond.fillna(False)

    n_pos = len(idx)
    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        target = pos + n
        if target < n_pos:
            exits.iloc[target] = True
        else:
            exits.iloc[n_pos - 1] = True

    return entries, exits