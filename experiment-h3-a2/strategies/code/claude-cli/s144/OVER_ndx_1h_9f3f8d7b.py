import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (50, 300, "int"),
    "session_close_hour": (14, 21, "int"),
}


def indicators(df, trend_n, session_close_hour):
    sma = df["close"].rolling(window=trend_n, min_periods=trend_n).mean()
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["hour"] = hour
    out["close_above_sma"] = (df["close"] > sma).astype(float)
    return out


def generate_signals(df, trend_n, session_close_hour):
    sma = df["close"].rolling(window=trend_n, min_periods=trend_n).mean()
    hour = pd.Series(df.index.hour, index=df.index)

    is_session_close_bar = hour == session_close_hour
    trend_up = df["close"] > sma

    entries = is_session_close_bar & trend_up

    is_session_open_bar = hour != hour.shift(1)
    exits = is_session_open_bar & (~is_session_close_bar)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits