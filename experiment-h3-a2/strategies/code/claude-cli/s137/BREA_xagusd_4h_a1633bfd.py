import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "vol_n": (10, 60, "int"),
    "vol_mult": (0.8, 2.5, "float"),
    "trend_n": (20, 100, "int"),
    "exit_n": (5, 30, "int"),
}


def indicators(df, donchian_n, vol_n, vol_mult, trend_n, exit_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    donchian_high = high.shift(1).rolling(donchian_n).max()
    exit_low = low.shift(1).rolling(exit_n).min()
    vol_median = volume.rolling(vol_n).median()
    vol_threshold = vol_median * vol_mult
    sma_trend = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["exit_low"] = exit_low
    out["volume"] = volume
    out["vol_median"] = vol_median
    out["vol_threshold"] = vol_threshold
    out["sma_trend"] = sma_trend
    out["close"] = close
    return out


def generate_signals(df, donchian_n, vol_n, vol_mult, trend_n, exit_n):
    ind = indicators(df, donchian_n, vol_n, vol_mult, trend_n, exit_n)

    breakout = ind["close"] > ind["donchian_high"]
    volume_confirm = ind["volume"] >= ind["vol_threshold"]
    trend_bias = ind["close"] > ind["sma_trend"]

    entries = breakout & volume_confirm & trend_bias
    exits = ind["close"] < ind["exit_low"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits