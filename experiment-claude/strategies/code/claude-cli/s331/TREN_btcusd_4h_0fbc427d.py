import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_len": (20, 80, "int"),
    "exit_len": (5, 40, "int"),
    "atr_mult": (0.8, 2.5, "float"),
    "trend_ma": (30, 150, "int"),
}


def indicators(df, entry_len, exit_len, atr_mult, trend_ma):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = close.rolling(entry_len).max()
    donchian_low = close.rolling(exit_len).min()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    atr_median200 = atr14.rolling(200).median()

    sma_trend = close.rolling(trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["atr14"] = atr14
    out["atr_median200"] = atr_median200
    out["sma_trend"] = sma_trend
    return out


def generate_signals(df, entry_len, exit_len, atr_mult, trend_ma):
    close = df["close"]
    ind = indicators(df, entry_len, exit_len, atr_mult, trend_ma)

    breakout_up = close >= ind["donchian_high"]
    vol_expansion = ind["atr14"] > (atr_mult * ind["atr_median200"])
    trend_ok = close > ind["sma_trend"]

    entries = breakout_up & vol_expansion & trend_ok
    entries = entries.fillna(False)

    breakdown = close <= ind["donchian_low"]
    below_trend = close < ind["sma_trend"]

    exits = breakdown | below_trend
    exits = exits.fillna(False)

    return entries, exits