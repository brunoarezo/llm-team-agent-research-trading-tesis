import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "n_ma": (10, 60, "int"),
    "slope_lag": (3, 25, "int"),
    "n_salida": (5, 40, "int"),
}


def indicators(df, n_canal, n_ma, slope_lag, n_salida):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.rolling(window=n_canal).max().shift(1)
    donchian_low_exit = low.rolling(window=n_salida).min().shift(1)

    ma = close.rolling(window=n_ma).mean()
    ma_lag = ma.shift(slope_lag)
    ma_slope = ma - ma_lag

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["ma"] = ma
    out["ma_lag"] = ma_lag
    out["ma_slope"] = ma_slope

    return out


def generate_signals(df, n_canal, n_ma, slope_lag, n_salida):
    ind = indicators(df, n_canal, n_ma, slope_lag, n_salida)
    close = df["close"]

    breakout_up = close > ind["donchian_high"]
    slope_positive = ind["ma"] > ind["ma_lag"]

    entries = (breakout_up & slope_positive).fillna(False)

    breakdown = close < ind["donchian_low_exit"]
    exits = breakdown.fillna(False)

    return entries, exits