import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_period": (100, 300, "int"),
    "entry_hour_utc": (19, 22, "int"),
    "exit_hour_utc": (14, 17, "int"),
}


def indicators(df, sma_period, entry_hour_utc, exit_hour_utc):
    close = df["close"]
    sma = close.rolling(window=sma_period, min_periods=sma_period).mean()
    trend_filter = close > sma

    hours = df.index.hour
    is_entry_bar = pd.Series(hours == entry_hour_utc, index=df.index)
    is_exit_bar = pd.Series(hours == exit_hour_utc, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["trend_filter"] = trend_filter.astype(float)
    out["is_entry_bar"] = is_entry_bar.astype(float)
    out["is_exit_bar"] = is_exit_bar.astype(float)
    return out


def generate_signals(df, sma_period, entry_hour_utc, exit_hour_utc):
    close = df["close"]
    sma = close.rolling(window=sma_period, min_periods=sma_period).mean()
    trend_filter = close > sma

    hours = df.index.hour
    is_entry_bar = pd.Series(hours == entry_hour_utc, index=df.index)
    is_exit_bar = pd.Series(hours == exit_hour_utc, index=df.index)

    entries = is_entry_bar & trend_filter
    exits = is_exit_bar

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits