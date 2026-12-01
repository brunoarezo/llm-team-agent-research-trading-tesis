import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_pct": (0.5, 3.0, "float"),
    "lookback": (10, 60, "int"),
    "hold_bars": (4, 40, "int"),
}


def indicators(df, drop_pct, lookback, hold_bars):
    close = df["close"]

    rolling_max = close.rolling(window=lookback, min_periods=lookback).max()
    drawdown_pct = (rolling_max - close) / rolling_max * 100.0

    dow = df.index.dayofweek  # Monday=0 ... Sunday=6
    is_weekend = pd.Series((dow == 5) | (dow == 6), index=df.index)
    is_monday = pd.Series(dow == 0, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["rolling_max"] = rolling_max
    out["drawdown_pct"] = drawdown_pct
    out["is_weekend"] = is_weekend
    out["is_monday"] = is_monday
    return out


def generate_signals(df, drop_pct, lookback, hold_bars):
    ind = indicators(df, drop_pct, lookback, hold_bars)
    drawdown_pct = ind["drawdown_pct"]
    is_weekend = ind["is_weekend"]
    is_monday = ind["is_monday"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry = is_weekend & (drawdown_pct >= drop_pct)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            reached_hold = bars_held >= hold_bars
            monday_reopen = bool(is_monday.iloc[i])
            if reached_hold or monday_reopen:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
            continue

        if bool(raw_entry.iloc[i]):
            entries.iloc[i] = True
            in_position = True
            bars_held = 0

    return entries, exits