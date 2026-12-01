import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_lookback": (10, 100, "int"),
    "hold_bars": (8, 60, "int"),
    "trend_ma": (30, 220, "int"),
}


def indicators(df, breakout_lookback, hold_bars, trend_ma):
    close = df["close"]

    prior_high = close.shift(1).rolling(window=breakout_lookback, min_periods=breakout_lookback).max()
    ma = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["trend_ma"] = ma
    out["close"] = close
    out["dist_to_high"] = close - prior_high
    out["dist_to_ma"] = close - ma
    return out


def generate_signals(df, breakout_lookback, hold_bars, trend_ma):
    close = df["close"]

    prior_high = close.shift(1).rolling(window=breakout_lookback, min_periods=breakout_lookback).max()
    ma = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    breakout = close > prior_high
    above_trend = close > ma

    raw_entry = breakout & above_trend
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    ma_vals = ma.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            below_ma = (not np.isnan(ma_vals[i])) and (close_vals[i] < ma_vals[i])
            if bars_in_trade >= hold_bars or below_ma:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if i > 0 and raw_entry_vals[i - 1]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits