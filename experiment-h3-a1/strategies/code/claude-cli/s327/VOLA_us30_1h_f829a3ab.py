import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ma": (10, 40, "int"),
    "k": (1.0, 3.5, "float"),
    "n_tr": (10, 40, "int"),
    "r_mult": (1.0, 3.0, "float"),
    "n_hold": (5, 60, "int"),
}


def indicators(df, n_ma, k, n_tr, r_mult, n_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma = close.rolling(n_ma).mean()
    sd = close.rolling(n_ma).std()
    lower_band = ma - k * sd

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_tr).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["tr"] = tr
    out["atr"] = atr
    out["dist_to_band"] = close - lower_band
    out["dist_to_ma"] = close - ma
    return out


def generate_signals(df, n_ma, k, n_tr, r_mult, n_hold):
    ind = indicators(df, n_ma, k, n_tr, r_mult, n_hold)
    close = df["close"]

    panic_close = close < ind["lower_band"]
    vol_expansion = ind["tr"] > (r_mult * ind["atr"])

    entries = (panic_close & vol_expansion).fillna(False)

    back_to_mean = close > ind["ma"]

    n = len(df)
    exit_by_time = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    for idx in entry_idx:
        target = idx + n_hold
        if target < n:
            exit_by_time.iloc[target] = True

    exits = (back_to_mean.fillna(False) | exit_by_time)

    return entries, exits