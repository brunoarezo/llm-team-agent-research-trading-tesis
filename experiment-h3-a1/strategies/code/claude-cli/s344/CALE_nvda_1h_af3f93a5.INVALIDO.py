import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_window": (10, 100, "int"),
    "stop_window": (5, 50, "int"),
    "hold_bars": (2, 16, "int"),
    "close_hour": (14, 16, "int"),
}


def indicators(df, trend_window, stop_window, hold_bars, close_hour):
    sma_trend = df["close"].rolling(trend_window).mean()
    sma_stop = df["close"].rolling(stop_window).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_stop"] = sma_stop
    out["dist_trend"] = df["close"] - sma_trend
    out["is_wed_close_hour"] = (
        (df.index.dayofweek == 2) & (df.index.hour == close_hour)
    ).astype(float)
    return out


def generate_signals(df, trend_window, stop_window, hold_bars, close_hour):
    close = df["close"]
    sma_trend = close.rolling(trend_window).mean()
    sma_stop = close.rolling(stop_window).mean()

    is_wed_close = (df.index.dayofweek == 2) & (df.index.hour == close_hour)
    entry_cond = is_wed_close & (close > sma_trend)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_cond_vals = entry_cond.values
    close_vals = close.values
    sma_stop_vals = sma_stop.values

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            stop_val = sma_stop_vals[i]
            stop_hit = (not np.isnan(stop_val)) and (close_vals[i] < stop_val)
            if bars_held >= hold_bars or stop_hit:
                exits.iloc[i] = True
                in_position = False

    return entries, exits