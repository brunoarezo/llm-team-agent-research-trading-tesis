import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_long": (20, 100, "int"),
    "slope_n": (3, 15, "int"),
    "rsi_n": (7, 21, "int"),
    "rsi_entry": (35.0, 55.0, "float"),
    "rsi_exit": (60.0, 80.0, "float"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, n_long, slope_n, rsi_n, rsi_entry, rsi_exit):
    close = df["close"]
    low = df["low"]

    sma_long = close.rolling(window=n_long, min_periods=n_long).mean()
    sma_slope = sma_long - sma_long.shift(slope_n)
    rsi = _rsi(close, rsi_n)
    prev_low = low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["sma_slope"] = sma_slope
    out["rsi"] = rsi
    out["prev_low"] = prev_low
    out["close"] = close
    return out


def generate_signals(df, n_long, slope_n, rsi_n, rsi_entry, rsi_exit):
    ind = indicators(df, n_long, slope_n, rsi_n, rsi_entry, rsi_exit)

    close = df["close"]

    trend_up = close > ind["sma_long"]
    slope_positive = ind["sma_slope"] > 0.0
    shallow_pullback = ind["rsi"] < rsi_entry
    higher_than_prev_low = close > ind["prev_low"]

    entries = trend_up & slope_positive & shallow_pullback & higher_than_prev_low
    entries = entries.fillna(False)

    rsi_overbought = ind["rsi"] > rsi_exit
    trend_broken = close < ind["sma_long"]

    exits = rsi_overbought | trend_broken
    exits = exits.fillna(False)

    return entries, exits