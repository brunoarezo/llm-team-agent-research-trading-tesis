import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (2, 6, "int"),
    "k_sigma": (1.5, 4.0, "float"),
    "vol_lookback": (48, 400, "int"),
    "mult_vol": (1.2, 3.5, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_barras, k_sigma, vol_lookback, mult_vol, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret_n = close.pct_change(n_barras)
    ret_1 = close.pct_change(1)

    vol_lookback = int(vol_lookback)
    n_barras = int(n_barras)

    std_ret_n = ret_1.rolling(vol_lookback, min_periods=vol_lookback).std() * np.sqrt(n_barras)

    avg_vol = volume.rolling(vol_lookback, min_periods=vol_lookback).mean().shift(1)
    vol_ratio = volume / avg_vol

    threshold = -k_sigma * std_ret_n

    close_prev_n = close.shift(n_barras)
    low_min_n = df["low"].rolling(n_barras, min_periods=n_barras).min()
    midpoint = (close_prev_n + low_min_n) / 2.0

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["std_ret_n"] = std_ret_n
    out["threshold"] = threshold
    out["vol_ratio"] = vol_ratio
    out["midpoint"] = midpoint
    out["low_min_n"] = low_min_n
    out["close_prev_n"] = close_prev_n
    return out


def generate_signals(df, n_barras, k_sigma, vol_lookback, mult_vol, hold_max):
    ind = indicators(df, n_barras, k_sigma, vol_lookback, mult_vol, hold_max)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond_drop = ind["ret_n"] < ind["threshold"]
    cond_vol = ind["vol_ratio"] > mult_vol
    entry_signal = (cond_drop & cond_vol).fillna(False)

    hold_max = int(hold_max)

    in_position = False
    entry_idx = -1
    midpoint_target = np.nan

    entry_positions = np.where(entry_signal.values)[0]
    entry_set = set(entry_positions.tolist())

    idx_arr = df.index
    close_vals = close.values
    midpoint_vals = ind["midpoint"].values

    for i in range(n):
        if not in_position:
            if i in entry_set:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                midpoint_target = midpoint_vals[i]
        else:
            bars_held = i - entry_idx
            recovered = (not np.isnan(midpoint_target)) and (close_vals[i] >= midpoint_target)
            if recovered or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                midpoint_target = np.nan

    return entries, exits