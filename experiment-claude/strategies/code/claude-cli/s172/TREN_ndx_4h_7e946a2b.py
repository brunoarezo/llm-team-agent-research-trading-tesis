import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "slope_n": (20, 100, "int"),
    "slope_lag": (3, 20, "int"),
    "exit_ma": (10, 60, "int"),
}

def indicators(df, donchian_n, slope_n, slope_lag, exit_ma):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.shift(1).rolling(donchian_n).max()
    donchian_low_exit = low.shift(1).rolling(max(donchian_n // 2, 1)).min()

    slope_ma = close.rolling(slope_n).mean()
    slope_ma_lagged = slope_ma.shift(slope_lag)
    slope_value = slope_ma - slope_ma_lagged

    exit_ma_series = close.rolling(exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["slope_ma"] = slope_ma
    out["slope_ma_lagged"] = slope_ma_lagged
    out["slope_value"] = slope_value
    out["exit_ma"] = exit_ma_series
    out["close"] = close
    return out

def generate_signals(df, donchian_n, slope_n, slope_lag, exit_ma):
    ind = indicators(df, donchian_n, slope_n, slope_lag, exit_ma)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    positive_slope = ind["slope_value"] > 0

    entries = breakout & positive_slope
    entries = entries.fillna(False)

    exit_ma_break = close < ind["exit_ma"]
    exit_donchian_break = close < ind["donchian_low_exit"]

    exits = exit_ma_break | exit_donchian_break
    exits = exits.fillna(False)

    return entries, exits