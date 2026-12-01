import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "pct_n": (50, 250, "int"),
    "vol_pct": (10.0, 40.0, "float"),
    "sma_n": (10, 100, "int"),
}


def indicators(df, vol_n, pct_n, vol_pct, sma_n):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    vol = log_ret.rolling(vol_n).std()

    vol_shift = vol.shift(1)
    pct_threshold = vol_shift.rolling(pct_n).quantile(vol_pct / 100.0)
    pct_median = vol_shift.rolling(pct_n).median()

    sma = close.rolling(sma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["vol"] = vol
    out["vol_shift"] = vol_shift
    out["pct_threshold"] = pct_threshold
    out["pct_median"] = pct_median
    out["sma"] = sma
    return out


def generate_signals(df, vol_n, pct_n, vol_pct, sma_n):
    ind = indicators(df, vol_n, pct_n, vol_pct, sma_n)
    close = df["close"]

    vol_shift = ind["vol_shift"]
    pct_threshold = ind["pct_threshold"]
    pct_median = ind["pct_median"]
    sma = ind["sma"]

    contraction = vol_shift < pct_threshold
    trend_up = close > sma

    entries = contraction & trend_up
    entries = entries.fillna(False)

    expansion = vol_shift > pct_median
    trend_broken = close < sma

    exits = expansion | trend_broken
    exits = exits.fillna(False)

    return entries, exits