import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "mult_rango": (1.0, 3.0, "float"),
    "hold_bars": (3, 20, "int"),
    "avg_window": (10, 40, "int"),
}


def indicators(df, lookback, mult_rango, hold_bars, avg_window):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = (high - low)
    avg_rango = rango.rolling(avg_window, min_periods=avg_window).mean().shift(1)

    min_prev = low.shift(1).rolling(lookback, min_periods=lookback).min()

    close_pos = low + 0.66 * (high - low)

    max_prev2 = high.shift(1).rolling(2, min_periods=2).max()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["avg_rango"] = avg_rango
    out["min_prev"] = min_prev
    out["close_pos_threshold"] = close_pos
    out["max_prev2"] = max_prev2
    return out


def generate_signals(df, lookback, mult_rango, hold_bars, avg_window):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, lookback, mult_rango, hold_bars, avg_window)
    min_prev = ind["min_prev"]
    avg_rango = ind["avg_rango"]
    close_pos_threshold = ind["close_pos_threshold"]
    max_prev2 = ind["max_prev2"]
    rango = ind["rango"]

    cond_sweep = low < min_prev
    cond_recovery = close > close_pos_threshold
    cond_range = rango > (mult_rango * avg_rango)

    signal_bar = cond_sweep & cond_recovery & cond_range
    signal_bar = signal_bar.fillna(False).astype(bool)

    entries = signal_bar.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    low_vals = low.to_numpy()

    for i in entry_idx:
        entry_close_target_bar = i
        stop_low = low_vals[i]
        target_high = max_prev2.iloc[i] if i < len(max_prev2) else np.nan

        exit_j = None
        max_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, max_j + 1):
            if not np.isnan(target_high) and close_vals[j] > target_high:
                exit_j = j
                break
            if close_vals[j] < stop_low:
                exit_j = j
                break
        if exit_j is None:
            exit_j = max_j
        if exit_j < n:
            exits.iloc[exit_j] = True

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits