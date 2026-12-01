import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "comp_mult": (0.4, 0.95, "float"),
    "trend_n": (20, 100, "int"),
    "exit_n": (5, 30, "int"),
    "stop_atr": (1.5, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, don_n, comp_mult, trend_n, exit_n, stop_atr):
    tr = _true_range(df)

    donchian_high = df["high"].rolling(don_n).max().shift(1)
    exit_low = df["low"].rolling(exit_n).min().shift(1)

    atr_short = tr.rolling(10).mean()
    atr_long = tr.rolling(50).mean()
    contraction_ratio = atr_short / atr_long

    trend_ma = df["close"].rolling(trend_n).mean()

    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["exit_low"] = exit_low
    out["atr_short"] = atr_short
    out["atr_long"] = atr_long
    out["contraction_ratio"] = contraction_ratio
    out["trend_ma"] = trend_ma
    out["atr14"] = atr14
    return out


def generate_signals(df, don_n, comp_mult, trend_n, exit_n, stop_atr):
    ind = indicators(df, don_n, comp_mult, trend_n, exit_n, stop_atr)

    breakout = df["close"] > ind["donchian_high"]
    contracted = ind["contraction_ratio"] < comp_mult
    above_trend = df["close"] > ind["trend_ma"]

    entries = (breakout & contracted & above_trend).fillna(False)

    exit_channel = df["close"] < ind["exit_low"]

    entry_price = df["close"].where(entries).ffill()
    stop_level = entry_price - stop_atr * ind["atr14"].where(entries).ffill()
    stop_hit = df["close"] < stop_level

    exits = (exit_channel | stop_hit).fillna(False)

    entries = entries & ~exits

    return entries, exits