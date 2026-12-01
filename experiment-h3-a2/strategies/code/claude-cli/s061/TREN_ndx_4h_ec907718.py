import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (10, 40, "int"),
    "n_slow": (40, 120, "int"),
    "vol_n": (10, 40, "int"),
    "vol_lookback": (100, 400, "int"),
    "vol_exit_pct": (70.0, 95.0, "float"),
}


def indicators(df, n_fast, n_slow, vol_n, vol_lookback, vol_exit_pct):
    close = df["close"]

    sma_fast = close.rolling(n_fast).mean()
    sma_slow = close.rolling(n_slow).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n).std()

    vol_median = realized_vol.rolling(vol_lookback).median()
    vol_upper = realized_vol.rolling(vol_lookback).quantile(vol_exit_pct / 100.0)

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["vol_upper"] = vol_upper
    return out


def generate_signals(df, n_fast, n_slow, vol_n, vol_lookback, vol_exit_pct):
    ind = indicators(df, n_fast, n_slow, vol_n, vol_lookback, vol_exit_pct)
    close = df["close"]

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    realized_vol = ind["realized_vol"]
    vol_median = ind["vol_median"]
    vol_upper = ind["vol_upper"]

    trend_ok = (close > sma_slow) & (sma_fast > sma_slow)
    vol_contracted = realized_vol < vol_median

    raw_entry = trend_ok & vol_contracted
    entries = raw_entry.shift(1).fillna(False).astype(bool)

    raw_exit = (close < sma_fast) | (realized_vol > vol_upper)
    exits = raw_exit.shift(1).fillna(False).astype(bool)

    valid = ind[["sma_fast", "sma_slow", "realized_vol", "vol_median", "vol_upper"]].notna().all(axis=1)
    entries = entries & valid
    exits = exits & valid

    return entries, exits