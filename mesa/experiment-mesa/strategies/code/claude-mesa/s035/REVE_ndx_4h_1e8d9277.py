import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_dev": (0.3, 1.5, "float"),
    "w_struct": (40, 320, "int"),
    "hold_max": (4, 14, "int"),
}


def indicators(df, k_dev, w_struct, hold_max):
    close = df["close"]

    med100 = close.rolling(100, min_periods=100).median()
    d = (med100 - close) / med100.clip(lower=1e-8)

    d_mean_prev = d.shift(1).rolling(250, min_periods=250).mean()
    d_std_prev = d.shift(1).rolling(250, min_periods=250).std(ddof=0)
    z_dev = (d - d_mean_prev) / d_std_prev.clip(lower=1e-8)

    half_w = max(int(w_struct // 2), 1)
    sma_w = close.rolling(w_struct, min_periods=w_struct).mean()
    sma_w_shifted = sma_w.shift(half_w)
    struct_up = sma_w > sma_w_shifted

    sma12 = close.rolling(12, min_periods=12).mean()
    exit_level_cross = close > sma12

    out = pd.DataFrame(index=df.index)
    out["med100"] = med100
    out["d"] = d
    out["z_dev"] = z_dev
    out["sma_w"] = sma_w
    out["sma_w_shifted"] = sma_w_shifted
    out["struct_up"] = struct_up.astype(float)
    out["sma12"] = sma12
    out["exit_level_cross"] = exit_level_cross.astype(float)

    return out


def generate_signals(df, k_dev, w_struct, hold_max):
    ind = indicators(df, k_dev, w_struct, hold_max)

    z_dev = ind["z_dev"]
    struct_up = ind["struct_up"] > 0.5
    exit_level_cross = ind["exit_level_cross"] > 0.5

    valid = z_dev.notna() & struct_up.notna()

    raw_entry = (z_dev >= k_dev) & struct_up & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_idx = -1

    raw_entry_vals = raw_entry.values
    exit_level_vals = exit_level_cross.values

    for i in range(n):
        if in_position:
            bars_held += 1
            cond_level = exit_level_vals[i]
            cond_hold = (i - entry_idx) >= hold_max
            if cond_level or cond_hold:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                bars_held = 0

    return entries, exits