import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_lookback": (10, 60, "int"),
    "k_std": (0.5, 3.0, "float"),
    "close_pos_thresh": (0.1, 0.5, "float"),
    "vol_ratio_thresh": (0.8, 1.5, "float"),
    "hold_bars": (1, 3, "int"),
}


def indicators(df, n_lookback, k_std, close_pos_thresh, vol_ratio_thresh, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    bar_return = close.pct_change()
    rolling_std = bar_return.rolling(n_lookback).std()
    down_threshold = -k_std * rolling_std

    hl_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / hl_range

    rolling_median_vol = volume.rolling(n_lookback).median()
    vol_ratio = volume / rolling_median_vol

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["down_threshold"] = down_threshold
    out["close_pos"] = close_pos
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, n_lookback, k_std, close_pos_thresh, vol_ratio_thresh, hold_bars):
    ind = indicators(df, n_lookback, k_std, close_pos_thresh, vol_ratio_thresh, hold_bars)

    cond_drop = ind["bar_return"] < ind["down_threshold"]
    cond_close_pos = ind["close_pos"] < close_pos_thresh
    cond_volume = ind["vol_ratio"] > vol_ratio_thresh

    entries = (cond_drop & cond_close_pos & cond_volume).fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    high_vals = df["high"].to_numpy()

    for i in entry_idx:
        entry_high = high_vals[i]
        max_bar = min(i + hold_bars, n - 1)
        exit_pos = max_bar
        for j in range(i + 1, max_bar + 1):
            if high_vals[j] > entry_high:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits