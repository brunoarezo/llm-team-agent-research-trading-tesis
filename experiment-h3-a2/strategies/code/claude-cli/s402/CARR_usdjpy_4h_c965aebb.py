import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drift_window": (60, 220, "int"),
    "pullback_window": (6, 25, "int"),
    "rsi_window": (6, 20, "int"),
    "rsi_entry": (30, 55, "float"),
    "max_hold": (4, 25, "int"),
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
    return rsi


def indicators(df, drift_window, pullback_window, rsi_window, rsi_entry, max_hold):
    close = df["close"]

    drift_ma = close.rolling(window=drift_window, min_periods=drift_window).mean()
    pullback_ma = close.rolling(window=pullback_window, min_periods=pullback_window).mean()
    rsi = _rsi(close, rsi_window)

    drift_up = close > drift_ma
    below_pullback_ma = close < pullback_ma

    out = pd.DataFrame(index=df.index)
    out["drift_ma"] = drift_ma
    out["pullback_ma"] = pullback_ma
    out["rsi"] = rsi
    out["drift_up"] = drift_up.astype(float)
    out["below_pullback_ma"] = below_pullback_ma.astype(float)
    out["close_minus_drift_ma"] = close - drift_ma
    out["close_minus_pullback_ma"] = close - pullback_ma
    return out


def generate_signals(df, drift_window, pullback_window, rsi_window, rsi_entry, max_hold):
    close = df["close"]

    drift_ma = close.rolling(window=drift_window, min_periods=drift_window).mean()
    pullback_ma = close.rolling(window=pullback_window, min_periods=pullback_window).mean()
    rsi = _rsi(close, rsi_window)

    drift_up = close > drift_ma
    below_pullback_ma = close < pullback_ma
    rsi_low = rsi < rsi_entry

    entries = drift_up & below_pullback_ma & rsi_low
    entries = entries.fillna(False)

    back_above_pullback = close > pullback_ma
    back_above_pullback = back_above_pullback.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_signal_arr = back_above_pullback.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)
    final_entries_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                bars_held = 0
                final_entries_arr[i] = True
        else:
            bars_held += 1
            if exit_signal_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(final_entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits