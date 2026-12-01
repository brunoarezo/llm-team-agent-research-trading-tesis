import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rsi_n": (2, 10, "int"),
    "rsi_entry": (5.0, 35.0, "float"),
    "trend_n": (100, 300, "int"),
    "rsi_exit": (50.0, 80.0, "float"),
    "exit_ma": (5, 50, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, rsi_n, rsi_entry, trend_n, rsi_exit, exit_ma):
    close = df["close"]

    rsi = _rsi(close, rsi_n)
    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()
    exit_ma_series = close.rolling(window=exit_ma, min_periods=exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["rsi"] = rsi
    out["trend_ma"] = trend_ma
    out["exit_ma"] = exit_ma_series
    out["close_above_trend"] = close > trend_ma
    out["close_above_exit_ma"] = close > exit_ma_series
    return out


def generate_signals(df, rsi_n, rsi_entry, trend_n, rsi_exit, exit_ma):
    close = df["close"]
    ind = indicators(df, rsi_n, rsi_entry, trend_n, rsi_exit, exit_ma)

    rsi = ind["rsi"]
    trend_ma = ind["trend_ma"]
    exit_ma_series = ind["exit_ma"]

    entries = (rsi < rsi_entry) & (close > trend_ma)

    cross_above_exit_ma = (close > exit_ma_series) & (
        close.shift(1) <= exit_ma_series.shift(1)
    )
    exits = (rsi > rsi_exit) | cross_above_exit_ma

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits