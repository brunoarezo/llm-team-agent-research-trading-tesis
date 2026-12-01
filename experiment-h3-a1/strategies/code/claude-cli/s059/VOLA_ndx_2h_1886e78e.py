import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_window": (5, 30, "int"),
    "lookback": (40, 200, "int"),
    "pct": (5.0, 40.0, "float"),
    "hold_bars": (2, 20, "int"),
    "exit_pct": (40.0, 70.0, "float"),
}


def indicators(df, range_window, lookback, pct, hold_bars, exit_pct):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    roll_max = high.rolling(range_window, min_periods=range_window).max()
    roll_min = low.rolling(range_window, min_periods=range_window).min()
    range_n = (roll_max - roll_min) / close

    entry_threshold = range_n.rolling(lookback, min_periods=lookback).quantile(
        pct / 100.0
    )
    exit_threshold = range_n.rolling(lookback, min_periods=lookback).quantile(
        exit_pct / 100.0
    )

    out = pd.DataFrame(index=df.index)
    out["range_n"] = range_n
    out["entry_threshold"] = entry_threshold
    out["exit_threshold"] = exit_threshold
    return out


def generate_signals(df, range_window, lookback, pct, hold_bars, exit_pct):
    ind = indicators(df, range_window, lookback, pct, hold_bars, exit_pct)
    range_n = ind["range_n"]
    entry_threshold = ind["entry_threshold"]
    exit_threshold = ind["exit_threshold"]

    valid = range_n.notna() & entry_threshold.notna() & exit_threshold.notna()

    entries = (range_n < entry_threshold) & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    range_vals = range_n.to_numpy()
    exit_thr_vals = exit_threshold.to_numpy()

    for i in entry_idx:
        target = min(i + hold_bars, n - 1)
        exited = False
        for j in range(i + 1, target + 1):
            if not np.isnan(range_vals[j]) and not np.isnan(exit_thr_vals[j]):
                if range_vals[j] >= exit_thr_vals[j]:
                    exits.iloc[j] = True
                    exited = True
                    break
        if not exited:
            exits.iloc[target] = True

    return entries, exits