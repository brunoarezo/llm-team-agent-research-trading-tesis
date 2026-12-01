import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_window": (30, 150, "int"),
    "rsi_len": (5, 30, "int"),
    "rsi_entry": (25.0, 50.0, "float"),
    "rsi_exit": (50.0, 75.0, "float"),
    "hold_max": (5, 60, "int"),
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
    rsi = rsi.where(~(avg_gain == 0.0) | (avg_loss != 0.0), 0.0)
    return rsi


def indicators(df, trend_window, rsi_len, rsi_entry, rsi_exit, hold_max):
    close = df["close"]
    sma = close.rolling(trend_window, min_periods=trend_window).mean()
    rsi = _rsi(close, rsi_len)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma
    out["rsi"] = rsi
    out["uptrend"] = (close > sma).astype(float)
    out["pullback"] = (rsi < rsi_entry).astype(float)
    out["exit_rsi"] = (rsi > rsi_exit).astype(float)
    return out


def generate_signals(df, trend_window, rsi_len, rsi_entry, rsi_exit, hold_max):
    close = df["close"]
    sma = close.rolling(trend_window, min_periods=trend_window).mean()
    rsi = _rsi(close, rsi_len)

    uptrend = (close > sma)
    pullback = (rsi < rsi_entry)
    exit_rsi = (rsi > rsi_exit)
    broke_trend = (close < sma)

    valid = sma.notna() & rsi.notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    uptrend_arr = uptrend.to_numpy()
    pullback_arr = pullback.to_numpy()
    exit_rsi_arr = exit_rsi.to_numpy()
    broke_trend_arr = broke_trend.to_numpy()
    valid_arr = valid.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if valid_arr[i] and uptrend_arr[i] and pullback_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_rsi_arr[i] or broke_trend_arr[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits