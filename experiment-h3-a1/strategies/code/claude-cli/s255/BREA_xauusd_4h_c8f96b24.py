import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "vol_n": (10, 60, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "tendencia_n": (20, 120, "int"),
}


def indicators(df, donchian_n, vol_n, vol_mult, tendencia_n):
    close = df["close"]
    volume = df["volume"]

    donchian_high_prev = df["high"].rolling(donchian_n).max().shift(1)
    donchian_low_exit_prev = df["low"].rolling(max(donchian_n // 2, 1)).min().shift(1)

    vol_avg = volume.rolling(vol_n).mean().shift(1)
    vol_ratio = volume / vol_avg

    trend_ma = close.rolling(tendencia_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_exit_prev"] = donchian_low_exit_prev
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["trend_ma"] = trend_ma
    out["close"] = close

    return out


def generate_signals(df, donchian_n, vol_n, vol_mult, tendencia_n):
    ind = indicators(df, donchian_n, vol_n, vol_mult, tendencia_n)

    close = df["close"]

    breakout_up = close > ind["donchian_high_prev"]
    activity_expansion = ind["vol_ratio"] > vol_mult
    above_trend = close > ind["trend_ma"]

    entries = breakout_up & activity_expansion & above_trend
    entries = entries.fillna(False)

    trailing_exit = close < ind["donchian_low_exit_prev"]
    trend_cross_down = close < ind["trend_ma"]

    exits = trailing_exit | trend_cross_down
    exits = exits.fillna(False)

    return entries, exits