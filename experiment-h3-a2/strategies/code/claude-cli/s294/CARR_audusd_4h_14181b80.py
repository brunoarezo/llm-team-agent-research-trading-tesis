import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tendencia_n": (30, 150, "int"),
    "rsi_n": (7, 28, "int"),
    "rsi_in": (30.0, 50.0, "float"),
    "rsi_out": (55.0, 75.0, "float"),
    "hold_max": (10, 60, "int"),
}


def _rsi(close, rsi_n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / rsi_n, min_periods=rsi_n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_n, min_periods=rsi_n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, tendencia_n, rsi_n, rsi_in, rsi_out, hold_max):
    close = df["close"]

    trend_ma = close.rolling(tendencia_n, min_periods=tendencia_n).mean()
    trend_ma_prev = trend_ma.shift(tendencia_n)
    trend_slope = trend_ma - trend_ma_prev

    rsi = _rsi(close, rsi_n)

    regime = (trend_slope > 0.0) & (close > trend_ma)

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["trend_slope"] = trend_slope
    out["rsi"] = rsi
    out["regime"] = regime.astype(float)
    return out


def generate_signals(df, tendencia_n, rsi_n, rsi_in, rsi_out, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, tendencia_n, rsi_n, rsi_in, rsi_out, hold_max)
    trend_ma = ind["trend_ma"]
    rsi = ind["rsi"]
    regime = ind["regime"] > 0.5

    pullback = rsi < rsi_in
    bullish_bar = close > open_

    raw_entry = regime & pullback & bullish_bar
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    rsi_vals = rsi.to_numpy()
    trend_vals = trend_ma.to_numpy()
    close_vals = close.to_numpy()
    entry_vals = raw_entry.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            rsi_i = rsi_vals[i]
            trend_i = trend_vals[i]
            close_i = close_vals[i]

            exit_rsi = (not np.isnan(rsi_i)) and rsi_i > rsi_out
            exit_regime = (not np.isnan(trend_i)) and close_i < trend_i
            exit_hold = bars_in_pos >= hold_max

            if exit_rsi or exit_regime or exit_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits