import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (10, 60, "int"),
    "exit_n": (5, 30, "int"),
    "trend_n": (20, 100, "int"),
    "slope_lag": (5, 40, "int"),
}


def indicators(df, entry_n, exit_n, trend_n, slope_lag):
    donchian_high = df["high"].rolling(entry_n).max().shift(1)
    donchian_low = df["low"].rolling(exit_n).min().shift(1)
    sma_trend = df["close"].rolling(trend_n).mean()
    sma_trend_lag = sma_trend.shift(slope_lag)
    slope = sma_trend - sma_trend_lag

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "donchian_low": donchian_low,
            "sma_trend": sma_trend,
            "sma_trend_lag": sma_trend_lag,
            "slope": slope,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_n, exit_n, trend_n, slope_lag):
    ind = indicators(df, entry_n, exit_n, trend_n, slope_lag)

    entries = (df["close"] > ind["donchian_high"]) & (ind["slope"] > 0)
    exits = (df["close"] < ind["donchian_low"]) | (ind["slope"] <= 0)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits