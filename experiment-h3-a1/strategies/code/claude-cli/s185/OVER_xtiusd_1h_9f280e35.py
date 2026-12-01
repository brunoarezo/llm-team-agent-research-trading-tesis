import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_hour": (14, 21, "int"),
    "trend_n": (10, 80, "int"),
    "hold_bars": (4, 16, "int"),
}


def indicators(df, close_hour, trend_n, hold_bars):
    sma = df["close"].rolling(window=trend_n, min_periods=trend_n).mean()
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["hour"] = hour
    out["close_above_sma"] = (df["close"] > sma).astype(float)
    out["is_close_hour"] = (hour == close_hour).astype(float)
    return out


def generate_signals(df, close_hour, trend_n, hold_bars):
    close = df["close"]
    sma = close.rolling(window=trend_n, min_periods=trend_n).mean()
    hour = pd.Series(df.index.hour, index=df.index)

    entries = (hour == close_hour) & (close > sma)
    entries = entries.fillna(False)

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exit_arr[exit_positions] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits