import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (30, 120, "int"),
    "pull_n": (5, 25, "int"),
    "rsi_n": (7, 21, "int"),
    "rsi_entry": (35.0, 55.0, "float"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(50.0)
    return rsi


def indicators(df, trend_n, pull_n, rsi_n, rsi_entry):
    close = df["close"]

    trend_ma = close.rolling(trend_n).mean()
    trend_ma_prev = trend_ma.shift(trend_n)
    trend_slope = trend_ma - trend_ma_prev

    pull_ma = close.rolling(pull_n).mean()

    rsi = _rsi(close, rsi_n)

    above_trend = close > trend_ma
    below_pull = close < pull_ma
    rsi_low = rsi < rsi_entry

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["trend_slope"] = trend_slope
    out["pull_ma"] = pull_ma
    out["rsi"] = rsi
    out["above_trend"] = above_trend.astype(float)
    out["below_pull"] = below_pull.astype(float)
    out["rsi_low"] = rsi_low.astype(float)

    return out


def generate_signals(df, trend_n, pull_n, rsi_n, rsi_entry):
    close = df["close"]

    trend_ma = close.rolling(trend_n).mean()
    trend_ma_prev = trend_ma.shift(trend_n)
    trend_slope_up = trend_ma > trend_ma_prev

    pull_ma = close.rolling(pull_n).mean()

    rsi = _rsi(close, rsi_n)

    above_trend = close > trend_ma
    pullback = (close < pull_ma) | (rsi < rsi_entry)

    entries = trend_slope_up & above_trend & pullback
    entries = entries.fillna(False)

    exits = (close > pull_ma) | (close < trend_ma)
    exits = exits.fillna(False)

    return entries, exits