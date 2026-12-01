import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (10, 60, "int"),
    "fast_ma": (5, 30, "int"),
    "rsi_n": (5, 30, "int"),
    "rsi_entry": (20.0, 45.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df, slow_ma, fast_ma, rsi_n, rsi_entry, hold_max):
    close = df["close"]

    fast_ma_line = close.rolling(fast_ma).mean()
    slow_ma_line = close.rolling(slow_ma).mean()
    slow_ma_long_line = close.rolling(slow_ma * 3).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.rolling(rsi_n).mean()
    avg_loss = loss.rolling(rsi_n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi_line = 100.0 - (100.0 / (1.0 + rs))
    rsi_line = rsi_line.fillna(50.0)

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma_line
    out["slow_ma"] = slow_ma_line
    out["slow_ma_long"] = slow_ma_long_line
    out["rsi"] = rsi_line
    return out


def generate_signals(df, slow_ma, fast_ma, rsi_n, rsi_entry, hold_max):
    ind = indicators(df, slow_ma, fast_ma, rsi_n, rsi_entry, hold_max)
    close = df["close"]

    carry_drift_on = ind["slow_ma"] > ind["slow_ma_long"]
    carry_drift_off = ind["slow_ma"] < ind["slow_ma_long"]
    pullback = (close < ind["fast_ma"]) & (ind["rsi"] < rsi_entry)
    raw_entry = (carry_drift_on & pullback).fillna(False)
    price_exit = (close > ind["fast_ma"]).fillna(False)
    trend_break_exit = carry_drift_off.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if price_exit.iloc[i] or trend_break_exit.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits