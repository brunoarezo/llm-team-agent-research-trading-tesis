import numpy as np
import pandas as pd

PARAM_SPACE = {
    "close_hour": (14, 22, "int"),
    "win_bars": (2, 6, "int"),
    "lookback": (20, 120, "int"),
    "drop_k": (0.5, 3.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, close_hour, win_bars, lookback, drop_k, hold_bars):
    close = df["close"]
    low = df["low"]

    ret_1 = np.log(close / close.shift(1))
    sigma_dia = ret_1.rolling(lookback, min_periods=lookback).std()

    ret_ventana = np.log(close / close.shift(win_bars))

    is_close_hour = (df.index.hour == int(close_hour)).astype(int)
    is_close_hour = pd.Series(is_close_hour, index=df.index)

    day_len = lookback
    low_min_prev = low.shift(1).rolling(day_len, min_periods=day_len).min()
    window_low = low.rolling(win_bars, min_periods=win_bars).min()

    threshold = -drop_k * sigma_dia * np.sqrt(win_bars)

    close_before_window = close.shift(win_bars)

    out = pd.DataFrame(index=df.index)
    out["ret_1"] = ret_1
    out["sigma_dia"] = sigma_dia
    out["ret_ventana"] = ret_ventana
    out["is_close_hour"] = is_close_hour
    out["low_min_prev"] = low_min_prev
    out["window_low"] = window_low
    out["threshold"] = threshold
    out["close_before_window"] = close_before_window
    return out


def generate_signals(df, close_hour, win_bars, lookback, drop_k, hold_bars):
    ind = indicators(df, close_hour, win_bars, lookback, drop_k, hold_bars)
    close = df["close"]

    structural_ok = ind["window_low"] > ind["low_min_prev"]

    trigger = (
        (ind["is_close_hour"] == 1)
        & (ind["ret_ventana"] < ind["threshold"])
        & structural_ok
        & ind["sigma_dia"].notna()
        & ind["low_min_prev"].notna()
    )

    entries = trigger.shift(1)
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)

    entry_idx = np.flatnonzero(entries.to_numpy())

    close_vals = close.to_numpy()
    close_before_vals = ind["close_before_window"].to_numpy()
    sigma_vals = ind["sigma_dia"].to_numpy()

    stop_k = drop_k

    for idx in entry_idx:
        entry_price = close_vals[idx]
        recovery_level = close_before_vals[idx]
        sigma_at_entry = sigma_vals[idx]
        if np.isnan(sigma_at_entry):
            stop_level = -np.inf
        else:
            stop_level = entry_price - stop_k * sigma_at_entry * np.sqrt(win_bars) * entry_price

        max_j = min(idx + hold_bars, n - 1)
        exited = False
        for j in range(idx + 1, max_j + 1):
            price_j = close_vals[j]
            hit_recovery = (not np.isnan(recovery_level)) and (price_j >= recovery_level)
            hit_stop = price_j <= stop_level
            if hit_recovery or hit_stop:
                exit_arr[j] = True
                exited = True
                break
        if not exited:
            exit_arr[max_j] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits