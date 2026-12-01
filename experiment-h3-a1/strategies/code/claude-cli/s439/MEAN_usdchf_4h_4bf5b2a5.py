import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 100, "int"),
    "dev_atr": (0.5, 3.5, "float"),
    "exit_atr": (0.0, 1.0, "float"),
    "max_hold": (5, 60, "int"),
}


def _atr(df, lookback):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(lookback, min_periods=lookback).mean()


def indicators(df, lookback, dev_atr, exit_atr, max_hold):
    close = df["close"]
    sma = close.rolling(lookback, min_periods=lookback).mean()
    atr = _atr(df, lookback)

    dev = (sma - close) / atr
    exit_level = sma - exit_atr * atr
    prev_min2 = close.shift(1).rolling(2, min_periods=2).min()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["dev_atr_value"] = dev
    out["exit_level"] = exit_level
    out["prev_min2"] = prev_min2
    return out


def generate_signals(df, lookback, dev_atr, exit_atr, max_hold):
    ind = indicators(df, lookback, dev_atr, exit_atr, max_hold)
    close = df["close"]

    valid = ind["sma"].notna() & ind["atr"].notna() & (ind["atr"] > 0) & ind["prev_min2"].notna()

    entry_cond = (ind["dev_atr_value"] >= dev_atr) & (close >= ind["prev_min2"]) & valid
    exit_price_cond = close > ind["exit_level"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = entry_cond.values
    exit_price_vals = exit_price_cond.values
    valid_vals = valid.values

    for i in range(n):
        if not in_position:
            if valid_vals[i] and entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_price_vals[i] or bars_held >= max_hold:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits