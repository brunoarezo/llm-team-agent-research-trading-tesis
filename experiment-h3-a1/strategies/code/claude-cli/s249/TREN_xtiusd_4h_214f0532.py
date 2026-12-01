import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "trend_n": (20, 150, "int"),
    "exit_n": (5, 40, "int"),
}


def indicators(df, donchian_n, trend_n, exit_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.rolling(donchian_n).max().shift(1)
    donchian_low_exit = low.rolling(exit_n).min().shift(1)
    trend_sma = close.rolling(trend_n).mean()

    return pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "donchian_low_exit": donchian_low_exit,
            "trend_sma": trend_sma,
        },
        index=df.index,
    )


def generate_signals(df, donchian_n, trend_n, exit_n):
    ind = indicators(df, donchian_n, trend_n, exit_n)
    close = df["close"]

    breakout_up = close > ind["donchian_high"]
    above_trend = close > ind["trend_sma"]
    entries = (breakout_up & above_trend).fillna(False)

    breakdown = close < ind["donchian_low_exit"]
    below_trend = close < ind["trend_sma"]
    exits = (breakdown | below_trend).fillna(False)

    return entries, exits