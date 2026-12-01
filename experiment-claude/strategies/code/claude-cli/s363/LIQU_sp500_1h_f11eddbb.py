import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "pos_umbral": (0.05, 0.35, "float"),
    "rango_mult": (1.1, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "vol_mult": (1.0, 2.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, pos_umbral, rango_mult, atr_n, vol_mult, hold_max):
    eps = 1e-9
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low
    close_pos = (close - low) / (bar_range + eps)

    avg_range = bar_range.rolling(atr_n).mean()
    avg_volume = volume.rolling(atr_n).mean()

    range_ratio = bar_range / (avg_range + eps)
    volume_ratio = volume / (avg_volume + eps)

    prior_high_2 = high.shift(1).rolling(2).max()

    out = pd.DataFrame(index=df.index)
    out["close_pos"] = close_pos
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_ratio"] = range_ratio
    out["avg_volume"] = avg_volume
    out["volume_ratio"] = volume_ratio
    out["prior_high_2"] = prior_high_2
    return out


def generate_signals(df, pos_umbral, rango_mult, atr_n, vol_mult, hold_max):
    ind = indicators(df, pos_umbral, rango_mult, atr_n, vol_mult, hold_max)

    close = df["close"]

    entry_condition = (
        (ind["close_pos"] < pos_umbral)
        & (ind["range_ratio"] > rango_mult)
        & (ind["volume_ratio"] > vol_mult)
    )

    entries = entry_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    recovery_level = np.nan

    for i in range(n):
        if not in_position and entries.iloc[i]:
            in_position = True
            entry_idx = i
            recovery_level = ind["prior_high_2"].iloc[i]
            continue

        if in_position:
            bars_held = i - entry_idx
            cond_recovery = (
                not math.isnan(recovery_level) and close.iloc[i] > recovery_level
            )
            cond_timeout = bars_held >= hold_max

            if cond_recovery or cond_timeout:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                recovery_level = np.nan

    return entries, exits