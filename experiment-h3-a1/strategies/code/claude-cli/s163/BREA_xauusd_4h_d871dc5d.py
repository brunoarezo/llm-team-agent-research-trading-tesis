import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (10, 60, "int"),
    "n_trend": (30, 200, "int"),
    "n_exit": (5, 30, "int"),
}


def indicators(df, n_break, n_trend, n_exit):
    close = df["close"]

    prev_close = close.shift(1)

    donchian_upper = prev_close.rolling(window=n_break, min_periods=n_break).max()
    donchian_lower = prev_close.rolling(window=n_exit, min_periods=n_exit).min()
    sma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["donchian_upper"] = donchian_upper
    out["donchian_lower"] = donchian_lower
    out["sma_trend"] = sma_trend

    return out


def generate_signals(df, n_break, n_trend, n_exit):
    ind = indicators(df, n_break, n_trend, n_exit)

    close = ind["close"]
    donchian_upper = ind["donchian_upper"]
    donchian_lower = ind["donchian_lower"]
    sma_trend = ind["sma_trend"]

    entries = (close > donchian_upper) & (close > sma_trend)
    exits = (close < donchian_lower) | (close < sma_trend)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits