import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_len": (20, 80, "int"),
    "exit_len": (5, 40, "int"),
    "trend_len": (30, 150, "int"),
    "slope_lag_frac": (0.3, 0.7, "float"),
}


def indicators(df, entry_len, exit_len, trend_len, slope_lag_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    entry_len = int(entry_len)
    exit_len = int(exit_len)
    trend_len = int(trend_len)

    donchian_high = high.rolling(entry_len).max().shift(1)
    donchian_low = low.rolling(exit_len).min().shift(1)

    trend_ma = close.rolling(trend_len).mean()

    slope_lag = max(1, int(round(trend_len * slope_lag_frac)))
    trend_ma_lagged = trend_ma.shift(slope_lag)
    trend_slope = trend_ma - trend_ma_lagged

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["trend_ma"] = trend_ma
    out["trend_ma_lagged"] = trend_ma_lagged
    out["trend_slope"] = trend_slope
    out["close"] = close
    return out


def generate_signals(df, entry_len, exit_len, trend_len, slope_lag_frac):
    ind = indicators(df, entry_len, exit_len, trend_len, slope_lag_frac)

    close = df["close"]

    slope_positive = ind["trend_slope"] > 0

    entries = (close > ind["donchian_high"]) & slope_positive
    exits = (close < ind["donchian_low"]) | (~slope_positive)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits