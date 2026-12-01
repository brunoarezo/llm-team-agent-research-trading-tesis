import pandas as pd
import numpy as np


PARAM_SPACE = {
    "entry_hour": (10, 16, "int"),
    "hold_bars": (3, 40, "int"),
    "trend_n": (50, 300, "int"),
}


def indicators(df, entry_hour, hold_bars, trend_n):
    close = df["close"]

    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    dayofweek = pd.Series(df.index.dayofweek, index=df.index)

    is_friday = (dayofweek == 4).astype(int)
    is_late_session = (hour >= entry_hour).astype(int)
    above_trend = (close > sma_trend).astype(int)

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "hour": hour,
            "dayofweek": dayofweek,
            "is_friday": is_friday,
            "is_late_session": is_late_session,
            "above_trend": above_trend,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_hour, hold_bars, trend_n):
    close = df["close"]

    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    hour = df.index.hour
    dayofweek = df.index.dayofweek

    is_friday = pd.Series(dayofweek == 4, index=df.index)
    is_late_session = pd.Series(hour >= entry_hour, index=df.index)
    above_trend = close > sma_trend

    entries = is_friday & is_late_session & above_trend
    entries = entries.fillna(False)

    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits