import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rsi_period": (2, 10, "int"),
    "rsi_threshold": (10.0, 30.0, "float"),
    "trend_ma": (100, 300, "int"),
    "low_lookback": (3, 15, "int"),
    "exit_ma": (5, 25, "int"),
    "max_bars": (5, 30, "int"),
}


def indicators(df, rsi_period, rsi_threshold, trend_ma, low_lookback, exit_ma, max_bars):
    close = df["close"]

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / rsi_period, adjust=False, min_periods=rsi_period).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_period, adjust=False, min_periods=rsi_period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)

    trend_sma = close.rolling(window=trend_ma, min_periods=trend_ma).mean()
    rolling_low = close.rolling(window=low_lookback, min_periods=low_lookback).min()
    exit_sma = close.rolling(window=exit_ma, min_periods=exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["rsi"] = rsi
    out["trend_sma"] = trend_sma
    out["rolling_low"] = rolling_low
    out["exit_sma"] = exit_sma
    out["is_min_of_window"] = (close <= rolling_low).astype(int)
    out["above_trend"] = (close > trend_sma).astype(int)
    return out


def generate_signals(df, rsi_period, rsi_threshold, trend_ma, low_lookback, exit_ma, max_bars):
    close = df["close"]
    ind = indicators(df, rsi_period, rsi_threshold, trend_ma, low_lookback, exit_ma, max_bars)

    entries = (
        (ind["rsi"] < rsi_threshold)
        & (close > ind["trend_sma"])
        & (close <= ind["rolling_low"])
    ).fillna(False)

    above_exit_ma = (close > ind["exit_sma"]).fillna(False)

    exits = pd.Series(False, index=df.index)
    bars_in_position = 0
    in_position = False

    entries_arr = entries.to_numpy()
    above_exit_arr = above_exit_ma.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_position += 1
            if above_exit_arr[i] or bars_in_position >= max_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
                continue
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits