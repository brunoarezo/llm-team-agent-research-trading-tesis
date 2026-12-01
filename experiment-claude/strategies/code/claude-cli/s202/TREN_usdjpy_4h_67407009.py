import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_bars": (10, 60, "int"),
    "n_corta": (5, 20, "int"),
    "n_larga": (20, 80, "int"),
    "vol_ratio_max": (0.7, 1.3, "float"),
    "vol_ratio_exit": (1.0, 2.0, "float"),
}


def indicators(df, trend_bars, n_corta, n_larga, vol_ratio_max, vol_ratio_exit):
    close = df["close"]

    sma = close.rolling(window=trend_bars, min_periods=trend_bars).mean()

    log_ret = np.log(close / close.shift(1))

    vol_corta = log_ret.rolling(window=n_corta, min_periods=n_corta).std()
    vol_larga = log_ret.rolling(window=n_larga, min_periods=n_larga).std()

    vol_ratio = vol_corta / vol_larga

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["log_ret"] = log_ret
    out["vol_corta"] = vol_corta
    out["vol_larga"] = vol_larga
    out["vol_ratio"] = vol_ratio
    out["vol_ratio_max"] = vol_ratio_max
    out["vol_ratio_exit"] = vol_ratio_exit

    return out


def generate_signals(df, trend_bars, n_corta, n_larga, vol_ratio_max, vol_ratio_exit):
    ind = indicators(df, trend_bars, n_corta, n_larga, vol_ratio_max, vol_ratio_exit)

    close = df["close"]
    sma = ind["sma"]
    vol_ratio = ind["vol_ratio"]

    trend_up = close > sma
    trend_down = close < sma

    vol_calm = vol_ratio < vol_ratio_max
    vol_expanded = vol_ratio > vol_ratio_exit

    entries = (trend_up & vol_calm).fillna(False)
    exits = (trend_down | vol_expanded).fillna(False)

    return entries, exits