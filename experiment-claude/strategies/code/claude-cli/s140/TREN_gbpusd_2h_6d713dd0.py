import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (5, 30, "int"),
    "n_slow": (40, 120, "int"),
    "hold_bars": (5, 40, "int"),
}

def indicators(df, n_fast, n_slow, hold_bars):
    sma_fast = df["close"].rolling(window=n_fast, min_periods=n_fast).mean()
    sma_slow = df["close"].rolling(window=n_slow, min_periods=n_slow).mean()
    uptrend = (sma_fast > sma_slow).astype(float)
    touch_fast = (df["low"] <= sma_fast).astype(float)
    close_above_fast = (df["close"] > sma_fast).astype(float)
    return pd.DataFrame(
        {
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "uptrend": uptrend,
            "touch_fast": touch_fast,
            "close_above_fast": close_above_fast,
        },
        index=df.index,
    )

def generate_signals(df, n_fast, n_slow, hold_bars):
    ind = indicators(df, n_fast, n_slow, hold_bars)
    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]

    uptrend = sma_fast > sma_slow
    pullback_touch = df["low"] <= sma_fast
    close_reclaim = df["close"] > sma_fast

    raw_entry = (uptrend & pullback_touch & close_reclaim).fillna(False)
    trend_break = (df["close"] < sma_slow).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    for i in range(len(df)):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if trend_break.iloc[i] or bars_in_trade >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits