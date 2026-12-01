import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_window": (80, 250, "int"),
    "trend_slope_window": (10, 40, "int"),
    "rsi_window": (5, 20, "int"),
    "rsi_entry": (25, 45, "float"),
    "rsi_exit": (50, 70, "float"),
}


def _rsi(close, window):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return rsi


def indicators(df, trend_window, trend_slope_window, rsi_window, rsi_entry, rsi_exit):
    close = df["close"]

    sma_trend = close.rolling(trend_window, min_periods=trend_window).mean()
    sma_trend_past = sma_trend.shift(trend_slope_window)
    trend_up = (close > sma_trend) & (sma_trend > sma_trend_past)

    rsi = _rsi(close, rsi_window)
    rsi_was_above_50 = (rsi.shift(1) > 50.0).rolling(rsi_window, min_periods=1).max().astype(bool)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_past"] = sma_trend_past
    out["trend_up"] = trend_up.astype(float)
    out["rsi"] = rsi
    out["rsi_was_above_50"] = rsi_was_above_50.astype(float)
    return out


def generate_signals(df, trend_window, trend_slope_window, rsi_window, rsi_entry, rsi_exit):
    close = df["close"]

    sma_trend = close.rolling(trend_window, min_periods=trend_window).mean()
    sma_trend_past = sma_trend.shift(trend_slope_window)
    trend_up = (close > sma_trend) & (sma_trend > sma_trend_past)

    rsi = _rsi(close, rsi_window)
    rsi_prev = rsi.shift(1)
    was_above_50 = (rsi_prev > 50.0).rolling(rsi_window, min_periods=1).max().astype(bool)

    entries = trend_up & (rsi < rsi_entry) & was_above_50
    entries = entries.fillna(False)

    exit_rsi = rsi > rsi_exit
    exit_trend_break = close < sma_trend
    exits = (exit_rsi | exit_trend_break).fillna(False)

    entries = entries & entries.notna()
    exits = exits & exits.notna()

    return entries.astype(bool), exits.astype(bool)