import numpy as np
import pandas as pd

PARAM_SPACE = {
    "anchor_n": (50, 300, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "vol_n": (10, 100, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, anchor_n, z_entry, vol_mult, vol_n, hold_max):
    ratio = df_a["close"] / df_b["close"]
    ratio_mean = ratio.rolling(anchor_n).mean()
    ratio_std = ratio.rolling(anchor_n).std()
    z = (ratio - ratio_mean) / ratio_std

    vol_a_mean = df_a["volume"].rolling(vol_n).mean()
    vol_b_mean = df_b["volume"].rolling(vol_n).mean()

    vol_a_ratio = df_a["volume"] / vol_a_mean
    vol_b_ratio = df_b["volume"] / vol_b_mean

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["ratio_mean"] = ratio_mean
    out["ratio_std"] = ratio_std
    out["z"] = z
    out["vol_a_ratio"] = vol_a_ratio
    out["vol_b_ratio"] = vol_b_ratio
    return out


def generate_signals(df_a, df_b, anchor_n, z_entry, vol_mult, vol_n, hold_max):
    ind = indicators(df_a, df_b, anchor_n, z_entry, vol_mult, vol_n, hold_max)
    z = ind["z"]
    vol_a_ratio = ind["vol_a_ratio"]
    vol_b_ratio = ind["vol_b_ratio"]

    b_spike = vol_b_ratio > vol_mult
    a_spike = vol_a_ratio > vol_mult
    activity_ok = b_spike & (~a_spike)

    entries_long = ((z < -z_entry) & activity_ok).fillna(False)
    entries_short = ((z > z_entry) & activity_ok).fillna(False)
    entries_short = entries_short & (~entries_long)

    z_prev = z.shift(1)
    exit_long_cross = ((z >= 0) & (z_prev < 0)).fillna(False)
    exit_short_cross = ((z <= 0) & (z_prev > 0)).fillna(False)

    n = len(df_a.index)
    positions = np.arange(n)

    def bars_since(signal):
        raw = np.where(signal.values, positions, -1)
        idx_series = pd.Series(raw, index=signal.index).replace(-1, np.nan).ffill()
        since = pd.Series(positions - idx_series.values, index=signal.index)
        return since, idx_series.notna()

    since_long, has_long = bars_since(entries_long)
    since_short, has_short = bars_since(entries_short)

    time_exit_long = (has_long & (since_long >= hold_max)).fillna(False)
    time_exit_short = (has_short & (since_short >= hold_max)).fillna(False)

    raw_exit_long = (exit_long_cross | time_exit_long).fillna(False)
    raw_exit_short = (exit_short_cross | time_exit_short).fillna(False)

    exits_long = raw_exit_long & (~entries_long) & (~entries_short)
    exits_short = raw_exit_short & (~entries_long) & (~entries_short) & (~exits_long)

    return (
        entries_long.astype(bool),
        exits_long.astype(bool),
        entries_short.astype(bool),
        exits_short.astype(bool),
    )