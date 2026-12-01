import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (5, 40, "int"),
    "ema_len": (10, 70, "int"),
    "max_hold": (5, 70, "int"),
}


def indicators(df, lookback, ema_len, max_hold):
    close = df["close"]

    rolling_max_close = close.rolling(window=lookback, min_periods=lookback).max()
    ema = close.ewm(span=ema_len, adjust=False, min_periods=ema_len).mean()
    is_new_high = (close >= rolling_max_close)
    above_ema = close > ema

    out = pd.DataFrame(index=df.index)
    out["rolling_max_close"] = rolling_max_close
    out["ema"] = ema
    out["is_new_high"] = is_new_high.astype(float)
    out["above_ema"] = above_ema.astype(float)
    out["dist_to_ema"] = close - ema
    return out


def generate_signals(df, lookback, ema_len, max_hold):
    close = df["close"]
    n = len(df)

    rolling_max_close = close.rolling(window=lookback, min_periods=lookback).max()
    ema = close.ewm(span=ema_len, adjust=False, min_periods=ema_len).mean()

    is_new_high = close >= rolling_max_close
    above_ema = close > ema
    below_ema = close < ema

    raw_entry = (is_new_high & above_ema).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    raw_entry_vals = raw_entry.values
    below_ema_vals = below_ema.fillna(False).values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            exit_signal = below_ema_vals[i] or (bars_held >= max_hold)
            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits