import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "trend_n": (20, 100, "int"),
    "slope_lag_div": (2, 8, "int"),
    "exit_n": (5, 40, "int"),
}


def indicators(df, don_n, trend_n, slope_lag_div, exit_n):
    close = df["close"]

    donchian_high_prev = df["high"].rolling(don_n).max().shift(1)
    donchian_low_exit_prev = df["low"].rolling(exit_n).min().shift(1)

    trend_ma = close.rolling(trend_n).mean()

    slope_lag = max(1, trend_n // slope_lag_div)
    trend_ma_lagged = trend_ma.shift(slope_lag)
    trend_slope = trend_ma - trend_ma_lagged

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_exit_prev"] = donchian_low_exit_prev
    out["trend_ma"] = trend_ma
    out["trend_ma_lagged"] = trend_ma_lagged
    out["trend_slope"] = trend_slope

    return out


def generate_signals(df, don_n, trend_n, slope_lag_div, exit_n):
    ind = indicators(df, don_n, trend_n, slope_lag_div, exit_n)

    close = ind["close"]

    breakout = close > ind["donchian_high_prev"]
    above_trend = close > ind["trend_ma"]
    positive_slope = ind["trend_slope"] > 0

    entries = breakout & above_trend & positive_slope

    trailing_exit = close < ind["donchian_low_exit_prev"]
    below_trend = close < ind["trend_ma"]

    exits = trailing_exit | below_trend

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits