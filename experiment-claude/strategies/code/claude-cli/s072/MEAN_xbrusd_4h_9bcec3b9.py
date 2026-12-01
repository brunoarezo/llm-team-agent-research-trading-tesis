import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "k": (1.0, 3.0, "float"),
    "trend_n": (30, 150, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_n, k, trend_n, hold_max):
    close = df["close"]

    ma = close.rolling(ma_n).mean()
    sd = close.rolling(ma_n).std()
    lower_band = ma - k * sd
    trend_ma = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["trend_ma"] = trend_ma
    return out


def generate_signals(df, ma_n, k, trend_n, hold_max):
    close = df["close"]

    ind = indicators(df, ma_n, k, trend_n, hold_max)
    ma = ind["ma"]
    lower_band = ind["lower_band"]
    trend_ma = ind["trend_ma"]

    valid = ma.notna() & lower_band.notna() & trend_ma.notna()

    raw_entry = (close < lower_band) & (close > trend_ma) & valid
    revert_exit = (close >= ma) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if revert_exit.iloc[i] or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits