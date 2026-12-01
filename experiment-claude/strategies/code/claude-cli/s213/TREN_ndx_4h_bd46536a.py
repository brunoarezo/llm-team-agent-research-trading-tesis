import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "exit_n": (5, 40, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "vol_n": (10, 60, "int"),
    "trend_n": (20, 150, "int"),
}


def indicators(df, donchian_n, exit_n, vol_mult, vol_n, trend_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    donchian_high = high.shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()
    exit_low = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()
    vol_sma = volume.rolling(window=vol_n, min_periods=vol_n).mean()
    trend_sma = close.rolling(window=trend_n, min_periods=trend_n).mean()
    vol_threshold = vol_mult * vol_sma

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["exit_low"] = exit_low
    out["vol_sma"] = vol_sma
    out["vol_threshold"] = vol_threshold
    out["trend_sma"] = trend_sma
    out["volume"] = volume
    out["close"] = close
    return out


def generate_signals(df, donchian_n, exit_n, vol_mult, vol_n, trend_n):
    ind = indicators(df, donchian_n, exit_n, vol_mult, vol_n, trend_n)

    entries = (
        (ind["close"] > ind["donchian_high"])
        & (ind["volume"] > ind["vol_threshold"])
        & (ind["close"] > ind["trend_sma"])
    )
    entries = entries.fillna(False)

    exits = ind["close"] < ind["exit_low"]
    exits = exits.fillna(False)

    return entries, exits