import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "breakout_bars": (8, 90, "int"),
    "hold_bars": (2, 14, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_bars": (8, 60, "int"),
}


def indicators(df, breakout_bars, hold_bars, stop_atr, atr_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prior_high = high.shift(1).rolling(window=breakout_bars, min_periods=breakout_bars).max()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_bars, min_periods=atr_bars).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["atr"] = atr
    out["breakout_margin"] = close - prior_high
    return out


def generate_signals(df, breakout_bars, hold_bars, stop_atr, atr_bars):
    close = df["close"]
    ind = indicators(df, breakout_bars, hold_bars, stop_atr, atr_bars)
    prior_high = ind["prior_high"]
    atr = ind["atr"]

    entries = (close > prior_high) & prior_high.notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan
    in_position = False

    close_vals = close.values
    entries_vals = entries.values
    atr_vals = atr.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_level = entry_price - stop_atr * entry_atr
            hit_stop = (not np.isnan(stop_level)) and close_vals[i] < stop_level
            time_exit = bars_held >= hold_bars
            if hit_stop or time_exit:
                exits.iloc[i] = True
                in_position = False
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            entry_atr = atr_vals[i]
            entries.iloc[i] = True
        else:
            entries.iloc[i] = False

    return entries, exits