import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "pct_bajo": (0.05, 0.45, "float"),
    "lookback": (30, 150, "int"),
    "ma_n": (10, 100, "int"),
    "hold_max": (5, 40, "int"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _rolling_percentile_rank(series, window):
    def _rank(x):
        if np.isnan(x).any():
            return np.nan
        last = x[-1]
        return np.sum(x <= last) / len(x)

    return series.rolling(window, min_periods=window).apply(_rank, raw=True)


def indicators(df, atr_n, pct_bajo, lookback, ma_n, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    atr_rank = _rolling_percentile_rank(atr, lookback)
    atr_median = atr.rolling(lookback, min_periods=lookback).median()

    sma = df["close"].rolling(ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_rank"] = atr_rank
    out["atr_median"] = atr_median
    out["sma"] = sma
    out["pct_bajo"] = pct_bajo
    out["hold_max"] = hold_max
    return out


def generate_signals(df, atr_n, pct_bajo, lookback, ma_n, hold_max):
    ind = indicators(df, atr_n, pct_bajo, lookback, ma_n, hold_max)

    atr = ind["atr"]
    atr_rank = ind["atr_rank"]
    atr_median = ind["atr_median"]
    sma = ind["sma"]
    close = df["close"]

    valid = atr_rank.notna() & sma.notna() & atr_median.notna() & atr.notna()
    raw_entry = valid & (atr_rank < pct_bajo) & (close > sma)
    vol_expand_exit = valid & (atr > atr_median)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    for i in range(len(df)):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if vol_expand_exit.iloc[i] or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits