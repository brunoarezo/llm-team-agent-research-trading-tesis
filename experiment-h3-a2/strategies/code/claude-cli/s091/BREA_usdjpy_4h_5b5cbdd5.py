import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "trend_n": (20, 100, "int"),
    "slope_lag_frac": (2, 6, "int"),
    "exit_n": (5, 30, "int"),
}


def indicators(df, donchian_n, trend_n, slope_lag_frac, exit_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.shift(1).rolling(donchian_n).max()
    donchian_low_exit = low.shift(1).rolling(exit_n).min()

    trend_ma = close.rolling(trend_n).mean()
    slope_lag = max(int(trend_n // slope_lag_frac), 1)
    trend_ma_lagged = trend_ma.shift(slope_lag)
    trend_slope = trend_ma - trend_ma_lagged

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["trend_ma"] = trend_ma
    out["trend_ma_lagged"] = trend_ma_lagged
    out["trend_slope"] = trend_slope
    out["close"] = close
    return out


def generate_signals(df, donchian_n, trend_n, slope_lag_frac, exit_n):
    ind = indicators(df, donchian_n, trend_n, slope_lag_frac, exit_n)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    above_trend = close > ind["trend_ma"]
    positive_slope = ind["trend_slope"] > 0

    entries = breakout & above_trend & positive_slope
    entries = entries.fillna(False)

    exit_low = close < ind["donchian_low_exit"]
    exit_trend = close < ind["trend_ma"]

    exits = (exit_low | exit_trend).fillna(False)

    return entries, exits