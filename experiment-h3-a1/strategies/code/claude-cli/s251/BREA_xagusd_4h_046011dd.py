import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (10, 60, "int"),
    "n_trend": (20, 120, "int"),
    "n_exit": (5, 40, "int"),
}


def indicators(df, n_break, n_trend, n_exit):
    prev_high = df["high"].shift(1)
    donchian_high = prev_high.rolling(window=n_break, min_periods=n_break).max()

    prev_low = df["low"].shift(1)
    donchian_low = prev_low.rolling(window=n_exit, min_periods=n_exit).min()

    trend_ma = df["close"].rolling(window=n_trend, min_periods=n_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["trend_ma"] = trend_ma
    out["close"] = df["close"]
    return out


def generate_signals(df, n_break, n_trend, n_exit):
    ind = indicators(df, n_break, n_trend, n_exit)

    close = ind["close"]
    donchian_high = ind["donchian_high"]
    donchian_low = ind["donchian_low"]
    trend_ma = ind["trend_ma"]

    valid = donchian_high.notna() & donchian_low.notna() & trend_ma.notna()

    entries = (close > donchian_high) & (close > trend_ma) & valid
    exits = ((close < donchian_low) | (close < trend_ma)) & valid

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits