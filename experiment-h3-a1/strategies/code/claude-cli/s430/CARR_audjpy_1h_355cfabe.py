import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (10, 20, "int"),
    "hold_bars": (3, 30, "int"),
    "trend_len": (30, 220, "int"),
}


def indicators(df, entry_hour, hold_bars, trend_len):
    close = df["close"]
    sma = close.rolling(trend_len, min_periods=trend_len).mean()

    idx = df.index
    try:
        weekday = idx.weekday
        hour = idx.hour
    except AttributeError:
        weekday = pd.Series(idx).dt.weekday.values
        hour = pd.Series(idx).dt.hour.values

    is_wednesday = pd.Series(weekday == 2, index=df.index)
    is_entry_hour = pd.Series(hour == entry_hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["close_above_sma"] = (close > sma).astype(float)
    out["is_wednesday"] = is_wednesday.astype(float)
    out["is_entry_hour"] = is_entry_hour.astype(float)
    return out


def generate_signals(df, entry_hour, hold_bars, trend_len):
    close = df["close"]
    sma = close.rolling(trend_len, min_periods=trend_len).mean()

    idx = df.index
    try:
        weekday = idx.weekday
        hour = idx.hour
    except AttributeError:
        weekday = pd.Series(idx).dt.weekday.values
        hour = pd.Series(idx).dt.hour.values

    is_wednesday = pd.Series(weekday == 2, index=df.index)
    is_entry_hour = pd.Series(hour == entry_hour, index=df.index)

    above_trend = close > sma

    raw_entry = is_wednesday & is_entry_hour & above_trend

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            trend_break = bool(above_trend.iloc[i] == False) if not pd.isna(sma.iloc[i]) else False
            time_exit = bars_since_entry >= hold_bars
            if trend_break or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if bool(raw_entry.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0

    return entries, exits