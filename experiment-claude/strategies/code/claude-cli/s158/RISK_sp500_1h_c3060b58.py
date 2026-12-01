import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "ny_close_hour": (16, 20, "int"),
}


def indicators(df, ma_n, ny_close_hour):
    close = df["close"]
    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    sma_shifted = sma.shift(1)

    hours = df.index.hour
    is_ny_close_bar = pd.Series(hours == ny_close_hour, index=df.index)
    ny_open_hour = (ny_close_hour - 7) % 24
    is_ny_open_bar = pd.Series(hours == ny_open_hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_shifted"] = sma_shifted
    out["above_regime"] = close > sma_shifted
    out["is_ny_close_bar"] = is_ny_close_bar
    out["is_ny_open_bar"] = is_ny_open_bar
    return out


def generate_signals(df, ma_n, ny_close_hour):
    ind = indicators(df, ma_n, ny_close_hour)

    entries = ind["is_ny_close_bar"] & ind["above_regime"]
    entries = entries.fillna(False)

    exits = ind["is_ny_open_bar"].fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits