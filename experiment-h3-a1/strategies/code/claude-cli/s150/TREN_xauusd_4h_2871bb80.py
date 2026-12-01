import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "ma_larga": (50, 250, "int"),
    "slope_lag": (3, 20, "int"),
    "ma_corta": (5, 40, "int"),
}


def indicators(df, donchian_n, ma_larga, slope_lag, ma_corta):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high_prev = high.rolling(donchian_n).max().shift(1)
    donchian_low_half_prev = low.rolling(max(donchian_n // 2, 1)).min().shift(1)

    ma_larga_series = close.rolling(ma_larga).mean()
    ma_larga_lag = ma_larga_series.shift(slope_lag)
    slope_larga = ma_larga_series - ma_larga_lag

    ma_corta_series = close.rolling(ma_corta).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_half_prev"] = donchian_low_half_prev
    out["ma_larga"] = ma_larga_series
    out["ma_larga_lag"] = ma_larga_lag
    out["slope_larga"] = slope_larga
    out["ma_corta"] = ma_corta_series
    out["close"] = close
    return out


def generate_signals(df, donchian_n, ma_larga, slope_lag, ma_corta):
    ind = indicators(df, donchian_n, ma_larga, slope_lag, ma_corta)

    breakout = ind["close"] > ind["donchian_high_prev"]
    slope_up = ind["slope_larga"] > 0
    entries = (breakout & slope_up).fillna(False)

    exit_trailing = ind["close"] < ind["ma_corta"]
    exit_donchian_low = ind["close"] < ind["donchian_low_half_prev"]
    exits = (exit_trailing | exit_donchian_low).fillna(False)

    return entries, exits