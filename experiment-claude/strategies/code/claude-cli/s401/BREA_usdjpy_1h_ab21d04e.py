import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "asia_bars": (4, 16, "int"),
    "range_pct": (0.5, 1.2, "float"),
    "trend_ma": (50, 400, "int"),
    "hold_bars": (4, 20, "int"),
}


def indicators(df, asia_bars, range_pct, trend_ma, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)

    asia_high = prev_high.rolling(asia_bars).max()
    asia_low = prev_low.rolling(asia_bars).min()

    asia_range = asia_high - asia_low
    range_ratio = asia_range / close

    median_range_ratio = range_ratio.rolling(200).median()

    sma_trend = close.rolling(trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["asia_high"] = asia_high
    out["asia_low"] = asia_low
    out["range_ratio"] = range_ratio
    out["median_range_ratio"] = median_range_ratio
    out["sma_trend"] = sma_trend
    out["breakout_level"] = asia_high
    return out


def generate_signals(df, asia_bars, range_pct, trend_ma, hold_bars):
    ind = indicators(df, asia_bars, range_pct, trend_ma, hold_bars)
    close = df["close"]

    compression_ok = ind["range_ratio"] < (range_pct * ind["median_range_ratio"])
    breakout_ok = close > ind["asia_high"]
    trend_ok = close > ind["sma_trend"]

    raw_entry = compression_ok & breakout_ok & trend_ok
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    asia_high_vals = ind["asia_high"].values
    close_vals = close.values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1
    breakout_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            false_breakout = (
                not np.isnan(close_vals[i])
                and not np.isnan(breakout_level)
                and close_vals[i] < breakout_level
            )
            if bars_held >= hold_bars or false_breakout:
                exits.iloc[i] = True
                in_position = False
                breakout_level = np.nan
                continue

        if not in_position and i > 0 and raw_entry_vals[i - 1]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            breakout_level = asia_high_vals[i - 1]

    return entries, exits