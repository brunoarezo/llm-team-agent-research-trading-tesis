import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "vol_pct": (20.0, 60.0, "float"),
    "exit_n": (5, 30, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, donchian_n, atr_n, vol_pct, exit_n, stop_atr):
    high_max_prev = df["high"].rolling(donchian_n).max().shift(1)
    low_min_prev = df["low"].rolling(exit_n).min().shift(1)

    tr = _true_range(df)
    atr = tr.rolling(atr_n).mean()
    atr_ratio = atr / df["close"]

    atr_pctile = atr_ratio.rolling(300, min_periods=50).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = high_max_prev
    out["donchian_low_prev"] = low_min_prev
    out["atr"] = atr
    out["atr_ratio"] = atr_ratio
    out["atr_pctile"] = atr_pctile
    out["vol_threshold"] = vol_pct
    return out


def generate_signals(df, donchian_n, atr_n, vol_pct, exit_n, stop_atr):
    ind = indicators(df, donchian_n, atr_n, vol_pct, exit_n, stop_atr)

    breakout = df["close"] > ind["donchian_high_prev"]
    contraction = ind["atr_pctile"] < vol_pct

    entries = (breakout & contraction).fillna(False)

    exit_breakdown = df["close"] < ind["donchian_low_prev"]

    entry_price = df["close"].where(entries).ffill()
    entry_atr = ind["atr"].where(entries).ffill()
    stop_level = entry_price - stop_atr * entry_atr
    stop_hit = df["close"] < stop_level

    exits = (exit_breakdown | stop_hit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits