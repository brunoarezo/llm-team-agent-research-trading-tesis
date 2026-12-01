import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (5, 30, "int"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, n_lookback, hold_max):
    prior_min_low = df["low"].shift(1).rolling(window=n_lookback, min_periods=n_lookback).min()
    signal_bar_high = df["high"]
    signal_bar_low = df["low"]

    out = pd.DataFrame(index=df.index)
    out["prior_min_low"] = prior_min_low
    out["signal_bar_high"] = signal_bar_high
    out["signal_bar_low"] = signal_bar_low
    out["sweep_and_recover"] = (
        (df["low"] < prior_min_low) & (df["close"] > prior_min_low) & (df["close"] > df["open"])
    )
    return out


def generate_signals(df, n_lookback, hold_max):
    n = len(df)
    ind = indicators(df, n_lookback, hold_max)

    sweep = ind["sweep_and_recover"].fillna(False).to_numpy()
    sig_high = ind["signal_bar_high"].to_numpy()
    sig_low = ind["signal_bar_low"].to_numpy()
    close = df["close"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    ref_high = np.nan
    ref_low = np.nan

    for i in range(n):
        if not in_position:
            # A signal on bar i-1 triggers an entry at the open of bar i
            if i >= 1 and sweep[i - 1]:
                entries[i] = True
                in_position = True
                entry_idx = i
                ref_high = sig_high[i - 1]
                ref_low = sig_low[i - 1]
        else:
            bars_held = i - entry_idx
            cond_tp = close[i] > ref_high
            cond_time = bars_held >= hold_max
            cond_sl = close[i] < ref_low

            if cond_tp or cond_time or cond_sl:
                exits[i] = True
                in_position = False
                entry_idx = -1
                ref_high = np.nan
                ref_low = np.nan

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)
    return entries, exits