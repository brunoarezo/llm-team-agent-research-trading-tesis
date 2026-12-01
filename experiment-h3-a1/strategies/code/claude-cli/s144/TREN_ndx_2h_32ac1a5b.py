import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (30, 200, "int"),
    "rsi_n": (5, 30, "int"),
    "rsi_entry": (20.0, 45.0, "float"),
    "rsi_exit": (50.0, 75.0, "float"),
    "max_hold": (5, 40, "int"),
}


def _rsi(close, rsi_n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / rsi_n, adjust=False, min_periods=rsi_n).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_n, adjust=False, min_periods=rsi_n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, trend_n, rsi_n, rsi_entry, rsi_exit, max_hold):
    close = df["close"]

    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()
    rsi = _rsi(close, rsi_n)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["rsi"] = rsi
    out["rsi_prev"] = rsi.shift(1)
    out["dist_to_sma"] = close - sma_trend
    return out


def generate_signals(df, trend_n, rsi_n, rsi_entry, rsi_exit, max_hold):
    close = df["close"]

    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()
    rsi = _rsi(close, rsi_n)
    rsi_prev = rsi.shift(1)

    uptrend = close > sma_trend

    entries = uptrend & (rsi < rsi_entry) & (rsi_prev >= rsi_entry)
    entries = entries.fillna(False)

    # Tiempo transcurrido desde la última entrada (causal: solo usa entradas
    # pasadas y presentes, sin mirar hacia adelante).
    entry_group = entries.cumsum()
    bars_since_entry = entry_group.groupby(entry_group).cumcount()
    bars_since_entry = bars_since_entry.where(entry_group > 0, 0)

    rsi_recovered = rsi > rsi_exit
    trend_broken = close < sma_trend
    time_stop = bars_since_entry >= max_hold

    exits = (rsi_recovered | trend_broken | time_stop).fillna(False)
    exits = exits & (entry_group > 0)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits