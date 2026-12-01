import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "exit_n": (5, 40, "int"),
    "vol_mult": (0.8, 2.5, "float"),
    "vol_n": (10, 60, "int"),
    "trend_ma": (20, 150, "int"),
}


def indicators(df, don_n, exit_n, vol_mult, vol_n, trend_ma):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    donchian_high = high.rolling(don_n, min_periods=don_n).max().shift(1)
    donchian_exit_low = low.rolling(exit_n, min_periods=exit_n).min().shift(1)
    vol_sma = volume.rolling(vol_n, min_periods=vol_n).mean()
    trend_sma = close.rolling(trend_ma, min_periods=trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_exit_low"] = donchian_exit_low
    out["vol_sma"] = vol_sma
    out["vol_threshold"] = vol_sma * vol_mult
    out["trend_sma"] = trend_sma
    return out


def generate_signals(df, don_n, exit_n, vol_mult, vol_n, trend_ma):
    ind = indicators(df, don_n, exit_n, vol_mult, vol_n, trend_ma)
    close = df["close"]
    volume = df["volume"]

    entries = (
        (close > ind["donchian_high"])
        & (volume > ind["vol_threshold"])
        & (close > ind["trend_sma"])
    ).fillna(False)

    exits = (close < ind["donchian_exit_low"]).fillna(False)

    return entries, exits