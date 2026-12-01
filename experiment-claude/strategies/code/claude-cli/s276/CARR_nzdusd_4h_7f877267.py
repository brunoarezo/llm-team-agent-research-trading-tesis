import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_short": (5, 30, "int"),
    "sma_long": (40, 150, "int"),
    "confirm_bars": (2, 8, "int"),
    "pullback_lookback": (2, 6, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, sma_short, sma_long, confirm_bars, pullback_lookback, hold_max):
    close = df["close"]
    low = df["low"]

    sma_short_line = close.rolling(sma_short).mean()
    sma_long_line = close.rolling(sma_long).mean()

    above_long = close > sma_long_line
    bars_above_long = above_long.astype(int).groupby(
        (~above_long).cumsum()
    ).cumsum()

    below_short = close < sma_short_line
    min_low_recent = low.rolling(pullback_lookback).min()
    no_new_low = close > min_low_recent

    out = pd.DataFrame(index=df.index)
    out["sma_short"] = sma_short_line
    out["sma_long"] = sma_long_line
    out["bars_above_long"] = bars_above_long
    out["below_short"] = below_short
    out["min_low_recent"] = min_low_recent
    out["no_new_low"] = no_new_low
    return out


def generate_signals(df, sma_short, sma_long, confirm_bars, pullback_lookback, hold_max):
    close = df["close"]
    ind = indicators(df, sma_short, sma_long, confirm_bars, pullback_lookback, hold_max)

    trend_ok = ind["bars_above_long"] >= confirm_bars
    pullback_ok = ind["below_short"]
    materialized = ind["no_new_low"]

    entries = (trend_ok & pullback_ok & materialized).fillna(False)

    resolved = close > ind["sma_short"]
    lost_anchor = close < ind["sma_long"]

    in_pos = False
    bars_in_pos = 0
    exits = pd.Series(False, index=df.index)
    entries_arr = entries.to_numpy()
    resolved_arr = resolved.to_numpy()
    lost_arr = lost_anchor.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_pos:
            bars_in_pos += 1
            if bool(resolved_arr[i]) or bool(lost_arr[i]) or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
        else:
            if entries_arr[i]:
                in_pos = True
                bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)
    entries = entries.fillna(False)
    exits = exits.fillna(False)
    return entries, exits