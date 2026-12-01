import pandas as pd
import numpy as np

PARAM_SPACE = {
    "imp_len": (3, 15, "int"),
    "vol_len": (20, 100, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "vol_ratio": (0.3, 0.9, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, imp_len, vol_len, k_sigma, vol_ratio, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    returns = close.pct_change()
    roll_std = returns.rolling(vol_len).std()
    cum_ret = close.pct_change(imp_len)
    vol_mean_imp = volume.rolling(imp_len).mean()
    vol_mean_base = volume.rolling(vol_len).mean()
    midpoint = (high + low) / 2.0

    move_threshold = -k_sigma * roll_std * np.sqrt(imp_len)
    volume_threshold = vol_ratio * vol_mean_base

    out = pd.DataFrame(index=df.index)
    out["cum_ret"] = cum_ret
    out["roll_std"] = roll_std
    out["move_threshold"] = move_threshold
    out["vol_mean_imp"] = vol_mean_imp
    out["vol_mean_base"] = vol_mean_base
    out["volume_threshold"] = volume_threshold
    out["midpoint"] = midpoint
    return out


def generate_signals(df, imp_len, vol_len, k_sigma, vol_ratio, hold_max):
    close = df["close"]
    ind = indicators(df, imp_len, vol_len, k_sigma, vol_ratio, hold_max)

    displacement = ind["cum_ret"] < ind["move_threshold"]
    liquidity_gap = ind["vol_mean_imp"] < ind["volume_threshold"]
    stabilization = close > ind["midpoint"]

    entries = (displacement & liquidity_gap & stabilization).fillna(False)

    ref_at_entry = close.shift(imp_len).where(entries)
    ref_level = ref_at_entry.ffill()

    n = len(df)
    idx_arr = np.arange(n)
    entry_idx = pd.Series(np.where(entries.values, idx_arr, np.nan), index=df.index)
    entry_idx_ffill = entry_idx.ffill()
    bars_since_entry = pd.Series(idx_arr, index=df.index) - entry_idx_ffill

    has_open_ref = ref_level.notna()
    exits = (has_open_ref & ((close >= ref_level) | (bars_since_entry >= hold_max))).fillna(False)

    return entries, exits