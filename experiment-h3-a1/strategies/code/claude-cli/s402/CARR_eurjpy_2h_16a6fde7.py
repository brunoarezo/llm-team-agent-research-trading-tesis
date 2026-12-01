import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (60, 500, "int"),
    "slope_lag": (10, 150, "int"),
    "fast_ma": (5, 60, "int"),
    "rsi_len": (5, 30, "int"),
    "rsi_level": (25, 55, "int"),
}


def _rsi(close, length):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(avg_gain != 0.0, rsi.where(avg_gain != 0.0, 0.0))
    return rsi


def indicators(df, slow_ma, slope_lag, fast_ma, rsi_len, rsi_level):
    close = df["close"]

    slow_sma = close.rolling(window=slow_ma, min_periods=slow_ma).mean()
    slow_sma_lagged = slow_sma.shift(slope_lag)
    slope = slow_sma - slow_sma_lagged

    fast_sma = close.rolling(window=fast_ma, min_periods=fast_ma).mean()

    rsi = _rsi(close, rsi_len)

    drift_up = (close > slow_sma) & (slope > 0.0)
    pullback = rsi < float(rsi_level)

    out = pd.DataFrame(index=df.index)
    out["slow_sma"] = slow_sma
    out["slow_sma_lagged"] = slow_sma_lagged
    out["slope"] = slope
    out["fast_sma"] = fast_sma
    out["rsi"] = rsi
    out["drift_up"] = drift_up.astype(float)
    out["pullback"] = pullback.astype(float)
    return out


def generate_signals(df, slow_ma, slope_lag, fast_ma, rsi_len, rsi_level):
    close = df["close"]

    slow_sma = close.rolling(window=slow_ma, min_periods=slow_ma).mean()
    slope = slow_sma - slow_sma.shift(slope_lag)
    fast_sma = close.rolling(window=fast_ma, min_periods=fast_ma).mean()
    rsi = _rsi(close, rsi_len)

    drift_up = (close > slow_sma) & (slope > 0.0)
    pullback = rsi < float(rsi_level)

    entries = (drift_up & pullback).fillna(False)

    drift_break = close < slow_sma
    back_above_fast = close > fast_sma
    exits = (back_above_fast | drift_break).fillna(False)

    entries = entries & ~exits

    return entries, exits