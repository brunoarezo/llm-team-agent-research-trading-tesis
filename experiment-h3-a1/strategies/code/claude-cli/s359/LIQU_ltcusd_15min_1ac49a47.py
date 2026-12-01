import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (10, 60, "int"),
    "ret_k": (1.5, 4.0, "float"),
    "vol_mult": (1.5, 4.0, "float"),
    "close_pos_thresh": (0.2, 0.5, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, vol_lookback, ret_k, vol_mult, close_pos_thresh, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    ret_std = ret.rolling(vol_lookback).std()
    vol_mean = volume.rolling(vol_lookback).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    ret_threshold = -ret_k * ret_std
    vol_threshold = vol_mult * vol_mean

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["ret_threshold"] = ret_threshold
    out["volume"] = volume
    out["vol_mean"] = vol_mean
    out["vol_threshold"] = vol_threshold
    out["close_pos"] = close_pos
    out["bar_range"] = high - low

    return out


def generate_signals(df, vol_lookback, ret_k, vol_mult, close_pos_thresh, hold_max):
    ind = indicators(df, vol_lookback, ret_k, vol_mult, close_pos_thresh, hold_max)

    capitulation = (
        (ind["ret"] < ind["ret_threshold"])
        & (ind["volume"] > ind["vol_threshold"])
        & (ind["close_pos"] < close_pos_thresh)
    )
    capitulation = capitulation.fillna(False)

    entries = capitulation

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high = df["high"]
    close = df["close"]

    entry_idx = np.flatnonzero(entries.values)

    for i in entry_idx:
        entry_high = high.iloc[i]
        limit = min(i + hold_max, n - 1)
        exit_pos = None
        for j in range(i + 1, limit + 1):
            if close.iloc[j] > entry_high:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    return entries, exits