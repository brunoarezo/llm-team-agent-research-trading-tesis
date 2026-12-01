import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 21, "int"),
    "lookback": (40, 150, "int"),
    "pct_lo": (0.10, 0.35, "float"),
    "streak": (2, 10, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, atr_n, lookback, pct_lo, streak):
    atr = _atr(df, atr_n)

    atr_pct_rank = atr.rolling(lookback, min_periods=lookback).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    atr_median = atr.rolling(lookback, min_periods=lookback).median()

    sma = df["close"].rolling(lookback, min_periods=lookback).mean()

    is_compressed = atr_pct_rank < pct_lo
    compressed_streak = is_compressed.rolling(streak, min_periods=streak).sum()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct_rank"] = atr_pct_rank
    out["atr_median"] = atr_median
    out["sma"] = sma
    out["is_compressed"] = is_compressed
    out["compressed_streak"] = compressed_streak
    return out


def generate_signals(df, atr_n, lookback, pct_lo, streak):
    ind = indicators(df, atr_n, lookback, pct_lo, streak)

    sustained_compression = ind["compressed_streak"] >= streak
    above_sma = df["close"] > ind["sma"]

    entries = (sustained_compression & above_sma).fillna(False)

    vol_normalized = ind["atr"] > ind["atr_median"]
    below_sma = df["close"] < ind["sma"]

    exits = (vol_normalized | below_sma).fillna(False)

    return entries, exits