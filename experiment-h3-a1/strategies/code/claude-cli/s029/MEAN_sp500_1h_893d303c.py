import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "n_atr": (5, 30, "int"),
    "k": (0.5, 3.0, "float"),
    "n_vol": (5, 30, "int"),
    "n_reg": (30, 150, "int"),
}


def indicators(df, n_ma, n_atr, k, n_vol, n_reg):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(n_ma, min_periods=n_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    z = (close - sma) / atr

    log_ret = np.log(close / close.shift(1))
    vol_short = log_ret.rolling(n_vol, min_periods=n_vol).std()
    vol_median = vol_short.rolling(n_reg, min_periods=n_reg).median()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["z"] = z
    out["vol_short"] = vol_short
    out["vol_median"] = vol_median
    out["vol_expanded"] = vol_short > vol_median

    return out


def generate_signals(df, n_ma, n_atr, k, n_vol, n_reg):
    ind = indicators(df, n_ma, n_atr, k, n_vol, n_reg)
    close = df["close"]

    entries = (ind["z"] < -k) & ind["vol_expanded"]
    exits = close >= ind["sma"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits