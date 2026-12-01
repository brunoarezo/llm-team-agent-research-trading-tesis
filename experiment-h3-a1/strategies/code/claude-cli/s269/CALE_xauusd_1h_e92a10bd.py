import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_entry": (0, 4, "int"),
    "hour_entry": (0, 23, "int"),
    "hold_bars": (4, 36, "int"),
    "n_filter": (10, 100, "int"),
}


def indicators(df, dow_entry, hour_entry, hold_bars, n_filter):
    close = df["close"]

    sma_filter = close.rolling(window=n_filter, min_periods=n_filter).mean()
    prev_close = close.shift(1)
    prev_sma = sma_filter.shift(1)

    dow = pd.Series(df.index.dayofweek, index=df.index, dtype=float)
    hour = pd.Series(df.index.hour, index=df.index, dtype=float)

    calendar_match = ((dow == dow_entry) & (hour == hour_entry)).astype(float)
    quality_filter = (prev_close > prev_sma).astype(float)

    out = pd.DataFrame(
        {
            "sma_filter": sma_filter,
            "prev_close": prev_close,
            "dow": dow,
            "hour": hour,
            "calendar_match": calendar_match,
            "quality_filter": quality_filter,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dow_entry, hour_entry, hold_bars, n_filter):
    close = df["close"]

    sma_filter = close.rolling(window=n_filter, min_periods=n_filter).mean()
    prev_close = close.shift(1)
    prev_sma = sma_filter.shift(1)

    dow = df.index.dayofweek
    hour = df.index.hour

    calendar_match = pd.Series((dow == dow_entry) & (hour == hour_entry), index=df.index)
    quality_filter = prev_close > prev_sma

    entries = (calendar_match & quality_filter).fillna(False).astype(bool)
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits