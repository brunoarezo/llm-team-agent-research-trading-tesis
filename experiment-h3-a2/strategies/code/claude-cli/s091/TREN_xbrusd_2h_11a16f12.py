import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (30, 150, "int"),
    "rsi_n": (5, 25, "int"),
    "rsi_buy": (25.0, 45.0, "float"),
    "rsi_exit": (50.0, 70.0, "float"),
    "max_hold": (5, 40, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, trend_n, rsi_n, rsi_buy, rsi_exit, max_hold):
    close = df["close"]
    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()
    rsi = _rsi(close, rsi_n)
    above_trend = close > trend_ma
    rsi_above_50_recent = (rsi > 50.0).rolling(5, min_periods=5).max().astype(bool)

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["rsi"] = rsi
    out["above_trend"] = above_trend
    out["rsi_above_50_recent"] = rsi_above_50_recent
    return out


def generate_signals(df, trend_n, rsi_n, rsi_buy, rsi_exit, max_hold):
    close = df["close"]
    ind = indicators(df, trend_n, rsi_n, rsi_buy, rsi_exit, max_hold)

    trend_ma = ind["trend_ma"]
    rsi = ind["rsi"]
    above_trend = ind["above_trend"]
    rsi_above_50_recent = ind["rsi_above_50_recent"]

    rsi_dip = rsi < rsi_buy

    entries = above_trend & rsi_dip & rsi_above_50_recent
    entries = entries.fillna(False)

    rsi_exit_signal = rsi > rsi_exit
    trend_break = close < trend_ma

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    rsi_exit_arr = rsi_exit_signal.fillna(False).to_numpy()
    trend_break_arr = trend_break.fillna(False).to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if rsi_exit_arr[i] or trend_break_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits