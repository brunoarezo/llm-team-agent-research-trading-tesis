import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "lookback": (50, 300, "int"),
    "pct_in": (5.0, 40.0, "float"),
    "pct_out": (60.0, 95.0, "float"),
    "ma_n": (10, 100, "int"),
}


def indicators(df, atr_n, lookback, pct_in, pct_out, ma_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()

    pct_in_level = atr.rolling(window=lookback, min_periods=lookback).quantile(
        pct_in / 100.0
    )
    pct_out_level = atr.rolling(window=lookback, min_periods=lookback).quantile(
        pct_out / 100.0
    )

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["pct_in_level"] = pct_in_level
    out["pct_out_level"] = pct_out_level
    out["ma"] = ma
    return out


def generate_signals(df, atr_n, lookback, pct_in, pct_out, ma_n):
    ind = indicators(df, atr_n, lookback, pct_in, pct_out, ma_n)

    atr = ind["atr"]
    pct_in_level = ind["pct_in_level"]
    pct_out_level = ind["pct_out_level"]
    ma = ind["ma"]
    close = df["close"]

    valid = atr.notna() & pct_in_level.notna() & pct_out_level.notna() & ma.notna()

    entries = valid & (atr < pct_in_level) & (close > ma)
    exits = valid & ((atr > pct_out_level) | (close < ma))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits