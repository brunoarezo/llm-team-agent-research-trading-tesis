import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_bars": (4, 24, "int"),
    "k_std": (1.0, 4.0, "float"),
    "vol_lookback": (100, 1000, "int"),
    "recovery_frac": (0.2, 0.9, "float"),
    "max_hold": (5, 100, "int"),
}


def indicators(df, n_bars, k_std, vol_lookback, recovery_frac, max_hold):
    close = df["close"]

    ret1 = close.pct_change()

    cum_ret_n = close.pct_change(n_bars)

    ret_n_std = ret1.rolling(n_bars).std()
    vol_scale = ret_n_std.rolling(vol_lookback).std()

    threshold = -k_std * vol_scale

    is_weekend = df.index.dayofweek.isin([5, 6])

    rolling_max_prev = close.shift(1).rolling(n_bars).max()

    drawdown_from_max = (close - rolling_max_prev) / rolling_max_prev

    out = pd.DataFrame(index=df.index)
    out["cum_ret_n"] = cum_ret_n
    out["threshold"] = threshold
    out["vol_scale"] = vol_scale
    out["is_weekend"] = is_weekend.astype(float)
    out["rolling_max_prev"] = rolling_max_prev
    out["drawdown_from_max"] = drawdown_from_max
    return out


def generate_signals(df, n_bars, k_std, vol_lookback, recovery_frac, max_hold):
    close = df["close"]
    ind = indicators(df, n_bars, k_std, vol_lookback, recovery_frac, max_hold)

    is_weekend = ind["is_weekend"].astype(bool)
    valid = ind["cum_ret_n"].notna() & ind["threshold"].notna()

    raw_entry = (ind["cum_ret_n"] < ind["threshold"]) & is_weekend & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_ref_max = np.nan
    entry_drawdown = np.nan

    raw_entry_arr = raw_entry.values
    close_arr = close.values
    roll_max_arr = ind["rolling_max_prev"].values

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                ref_max = roll_max_arr[i]
                if not np.isnan(ref_max) and ref_max > 0:
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    entry_ref_max = ref_max
                    entry_price = close_arr[i]
                    entry_drawdown = entry_ref_max - entry_price
        else:
            bars_held = i - entry_idx
            recovered = close_arr[i] - entry_price
            target_recovery = recovery_frac * entry_drawdown if entry_drawdown > 0 else np.inf

            exit_now = False
            if entry_drawdown > 0 and recovered >= target_recovery:
                exit_now = True
            if bars_held >= max_hold:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_ref_max = np.nan
                entry_drawdown = np.nan

    return entries, exits