import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dow_entry": (0, 4, "int"),
    "dow_exit": (0, 4, "int"),
    "hour_entry": (0, 20, "int"),
    "n_trend": (5, 50, "int"),
    "hold_max": (6, 40, "int"),
}


def indicators(df, dow_entry, dow_exit, hour_entry, n_trend, hold_max):
    close = df["close"]

    sma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()
    trend_gap = close - sma_trend

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    entry_mask = (dow == dow_entry) & (hour >= hour_entry)
    date_key = df.index.normalize()
    entry_first_of_day = entry_mask & (entry_mask.groupby(date_key).cumsum() == 1)

    trend_ok = close > sma_trend
    raw_entry = (entry_first_of_day & trend_ok).fillna(False)

    entry_count = raw_entry.cumsum()
    bars_since_entry = df.groupby(entry_count).cumcount()
    bars_since_entry = bars_since_entry.where(entry_count > 0, other=0)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["trend_gap"] = trend_gap
    out["dow"] = dow.astype(float)
    out["hour"] = hour.astype(float)
    out["bars_since_entry"] = bars_since_entry.astype(float)
    return out


def generate_signals(df, dow_entry, dow_exit, hour_entry, n_trend, hold_max):
    close = df["close"]

    sma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    entry_mask = (dow == dow_entry) & (hour >= hour_entry)
    exit_mask = (dow == dow_exit) & (hour >= hour_entry)

    date_key = df.index.normalize()
    entry_first_of_day = entry_mask & (entry_mask.groupby(date_key).cumsum() == 1)
    exit_first_of_day = exit_mask & (exit_mask.groupby(date_key).cumsum() == 1)

    trend_ok = close > sma_trend
    entries = (entry_first_of_day & trend_ok).fillna(False)

    entry_count = entries.cumsum()
    bars_since_entry = df.groupby(entry_count).cumcount()
    bars_since_entry = bars_since_entry.where(entry_count > 0, other=0)

    forced_exit = (entry_count > 0) & (bars_since_entry >= hold_max)

    exits = ((exit_first_of_day | forced_exit) & (entry_count > 0)).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits