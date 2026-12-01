import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "rango_frac": (0.2, 0.6, "float"),
    "hold_bars": (3, 24, "int"),
}


def indicators(df, lookback, rango_frac, hold_bars):
    tick_vol = df["volume"]

    rolling_max_tv = tick_vol.rolling(window=lookback, min_periods=lookback).max()
    is_max_tick_bar = (tick_vol >= rolling_max_tv).astype(float)

    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / rng
    close_pos = close_pos.fillna(1.0)

    closes_low = (close_pos < rango_frac).astype(float)

    out = pd.DataFrame(index=df.index)
    out["tick_volume"] = tick_vol
    out["rolling_max_tick_volume"] = rolling_max_tv
    out["is_max_tick_bar"] = is_max_tick_bar
    out["close_pos_in_range"] = close_pos
    out["closes_low"] = closes_low
    out["entry_bar_high"] = df["high"]
    return out


def generate_signals(df, lookback, rango_frac, hold_bars):
    ind = indicators(df, lookback, rango_frac, hold_bars)

    entries = (ind["is_max_tick_bar"] > 0) & (ind["closes_low"] > 0)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    high_vals = df["high"].values

    for idx in entry_idx:
        entry_high = high_vals[idx]
        exit_idx = min(idx + hold_bars, n - 1)

        early_exit_idx = None
        max_scan = min(idx + hold_bars, n - 1)
        for j in range(idx + 1, max_scan + 1):
            if high_vals[j] > entry_high:
                early_exit_idx = j
                break

        final_idx = early_exit_idx if early_exit_idx is not None else exit_idx
        if final_idx > idx:
            exits.iloc[final_idx] = True
        elif final_idx == idx and idx == n - 1:
            exits.iloc[idx] = True

    return entries, exits