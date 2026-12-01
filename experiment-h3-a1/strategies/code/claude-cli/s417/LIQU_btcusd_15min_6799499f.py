import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (20, 250, "int"),
    "drop_sigma": (1.0, 4.0, "float"),
    "vol_quantile": (0.3, 1.2, "float"),
    "act_lookback": (20, 250, "int"),
    "hold_bars": (2, 24, "int"),
}


def indicators(df, vol_lookback, drop_sigma, vol_quantile, act_lookback, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()

    sigma = ret.rolling(vol_lookback, min_periods=vol_lookback).std()

    med_vol = volume.rolling(act_lookback, min_periods=act_lookback).median()

    drop_threshold = -drop_sigma * sigma
    vol_threshold = vol_quantile * med_vol

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["drop_threshold"] = drop_threshold
    out["volume"] = volume
    out["med_vol"] = med_vol
    out["vol_threshold"] = vol_threshold
    out["anomalous_drop"] = ret < drop_threshold
    out["low_activity"] = volume < vol_threshold

    return out


def generate_signals(df, vol_lookback, drop_sigma, vol_quantile, act_lookback, hold_bars):
    ind = indicators(df, vol_lookback, drop_sigma, vol_quantile, act_lookback, hold_bars)
    close = df["close"]

    entries = (ind["anomalous_drop"] & ind["low_activity"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    close_vals = close.to_numpy()

    for i in entry_idx:
        if i == 0:
            continue
        ref_close = close_vals[i - 1]
        exit_i = None
        max_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, max_j + 1):
            if close_vals[j] > ref_close:
                exit_i = j
                break
        if exit_i is None:
            exit_i = max_j
        if exit_i < n:
            exits.iloc[exit_i] = True

    return entries, exits