import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_fast": (5, 30, "int"),
    "n_slow": (30, 120, "int"),
    "n_vol": (5, 40, "int"),
    "vol_lookback": (100, 400, "int"),
    "exit_vol_pct": (0.75, 0.97, "float"),
}


def indicators(df, n_fast, n_slow, n_vol, vol_lookback, exit_vol_pct):
    close = df["close"]

    sma_fast = close.rolling(n_fast).mean()
    sma_slow = close.rolling(n_slow).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(n_vol).std()

    vol_median = realized_vol.rolling(vol_lookback, min_periods=vol_lookback).median()
    vol_high_threshold = realized_vol.rolling(
        vol_lookback, min_periods=vol_lookback
    ).quantile(exit_vol_pct)

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["vol_high_threshold"] = vol_high_threshold
    return out


def generate_signals(df, n_fast, n_slow, n_vol, vol_lookback, exit_vol_pct):
    ind = indicators(df, n_fast, n_slow, n_vol, vol_lookback, exit_vol_pct)
    close = df["close"]

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    realized_vol = ind["realized_vol"]
    vol_median = ind["vol_median"]
    vol_high_threshold = ind["vol_high_threshold"]

    valid = sma_fast.notna() & sma_slow.notna() & realized_vol.notna() & vol_median.notna()

    entries = (
        (close > sma_slow)
        & (sma_fast > sma_slow)
        & (realized_vol < vol_median)
        & valid
    )

    exits = (close < sma_fast) | (
        (realized_vol > vol_high_threshold) & vol_high_threshold.notna()
    )

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits