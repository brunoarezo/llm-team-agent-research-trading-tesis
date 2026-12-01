import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),
    "slow_n": (30, 100, "int"),
    "persist_n": (10, 40, "int"),
    "persist_frac": (0.45, 0.75, "float"),
}


def indicators(df, fast_n, slow_n, persist_n, persist_frac):
    close = df["close"]

    fast_ma = close.rolling(fast_n).mean()
    slow_ma = close.rolling(slow_n).mean()

    up_close = (close > close.shift(1)).astype(float)
    persist_frac_series = up_close.rolling(persist_n).mean()

    persist_low = close.rolling(persist_n).min()

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["ma_diff"] = fast_ma - slow_ma
    out["persist_frac_series"] = persist_frac_series
    out["persist_low"] = persist_low
    out["persist_frac_threshold"] = persist_frac
    return out


def generate_signals(df, fast_n, slow_n, persist_n, persist_frac):
    close = df["close"]

    fast_ma = close.rolling(fast_n).mean()
    slow_ma = close.rolling(slow_n).mean()

    up_close = (close > close.shift(1)).astype(float)
    persist_frac_series = up_close.rolling(persist_n).mean()

    persist_low = close.rolling(persist_n).min()

    ma_bull = fast_ma > slow_ma
    ma_bear = fast_ma < slow_ma
    persistence_ok = persist_frac_series > persist_frac

    entries = ma_bull & persistence_ok
    exits = ma_bear | (close < persist_low)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits