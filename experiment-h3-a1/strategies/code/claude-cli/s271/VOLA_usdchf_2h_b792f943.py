import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "ma_period": (5, 40, "int"),
    "lookback": (50, 300, "int"),
    "low_pct": (5.0, 30.0, "float"),
    "high_pct": (60.0, 95.0, "float"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def indicators(df, atr_period, ma_period, lookback, low_pct, high_pct):
    atr = _atr(df, atr_period)
    ma = df["close"].rolling(ma_period, min_periods=ma_period).mean()

    low_thr = atr.rolling(lookback, min_periods=lookback).quantile(low_pct / 100.0)
    high_thr = atr.rolling(lookback, min_periods=lookback).quantile(high_pct / 100.0)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ma"] = ma
    out["atr_low_threshold"] = low_thr
    out["atr_high_threshold"] = high_thr
    out["close_below_ma"] = df["close"] < ma
    return out


def generate_signals(df, atr_period, ma_period, lookback, low_pct, high_pct):
    ind = indicators(df, atr_period, ma_period, lookback, low_pct, high_pct)

    compressed = ind["atr"] < ind["atr_low_threshold"]
    below_ma = ind["close_below_ma"]

    entry_signal = compressed & below_ma
    entries = entry_signal.shift(1, fill_value=False)

    cross_above_ma = df["close"] > ind["ma"]
    expansion_break = ind["atr"] > ind["atr_high_threshold"]

    exit_signal = cross_above_ma | expansion_break
    exits = exit_signal.shift(1, fill_value=False)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits