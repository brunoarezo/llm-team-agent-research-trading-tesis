import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 25, "int"),
    "lookback": (30, 120, "int"),
    "pct_low": (10.0, 40.0, "float"),
    "ma_len": (10, 60, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, atr_n, lookback, pct_low, ma_len):
    atr = _atr(df, atr_n)

    # Percentil rolling (causal): rango de valores pasados de ATR en la ventana lookback
    atr_pct_threshold = atr.rolling(window=lookback, min_periods=lookback).quantile(
        pct_low / 100.0
    )
    atr_median = atr.rolling(window=lookback, min_periods=lookback).median()

    ma = df["close"].rolling(window=ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct_threshold"] = atr_pct_threshold
    out["atr_median"] = atr_median
    out["ma"] = ma
    out["close"] = df["close"]
    return out


def generate_signals(df, atr_n, lookback, pct_low, ma_len):
    ind = indicators(df, atr_n, lookback, pct_low, ma_len)

    compressed = ind["atr"] < ind["atr_pct_threshold"]
    above_ma = ind["close"] > ind["ma"]

    entries = (compressed & above_ma).fillna(False)

    regime_end = ind["atr"] > ind["atr_median"]
    below_ma = ind["close"] < ind["ma"]

    exits = (regime_end | below_ma).fillna(False)

    return entries, exits