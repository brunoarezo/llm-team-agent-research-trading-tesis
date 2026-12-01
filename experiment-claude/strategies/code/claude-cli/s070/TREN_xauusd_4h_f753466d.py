import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (5, 30, "int"),
    "n_slow": (30, 100, "int"),
    "n_vol": (5, 30, "int"),
    "vol_lookback": (100, 250, "int"),
    "vol_exit_pct": (0.80, 0.98, "float"),
}


def indicators(df, n_fast, n_slow, n_vol, vol_lookback, vol_exit_pct):
    close = df["close"]

    sma_fast = close.rolling(n_fast).mean()
    sma_slow = close.rolling(n_slow).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(n_vol).std()

    vol_median = realized_vol.rolling(vol_lookback).median()
    vol_p90 = realized_vol.rolling(vol_lookback).quantile(vol_exit_pct)

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["vol_p90"] = vol_p90
    return out


def generate_signals(df, n_fast, n_slow, n_vol, vol_lookback, vol_exit_pct):
    ind = indicators(df, n_fast, n_slow, n_vol, vol_lookback, vol_exit_pct)
    close = df["close"]

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    realized_vol = ind["realized_vol"]
    vol_median = ind["vol_median"]
    vol_p90 = ind["vol_p90"]

    entries = (
        (close > sma_slow)
        & (sma_fast > sma_slow)
        & (realized_vol < vol_median)
    ).fillna(False)

    exits = (
        (close < sma_fast)
        | (realized_vol > vol_p90)
    ).fillna(False)

    return entries, exits