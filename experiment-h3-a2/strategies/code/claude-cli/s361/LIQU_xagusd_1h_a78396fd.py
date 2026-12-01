import pandas as pd
import numpy as np

PARAM_SPACE = {
    "cierre_decil": (0.05, 0.30, "float"),
    "rango_mult": (1.1, 2.5, "float"),
    "lookback": (10, 40, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, cierre_decil, rango_mult, lookback, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    r = high - low
    r_safe = r.replace(0, np.nan)

    close_pos = (close - low) / r_safe

    avg_range = r.rolling(lookback).mean()
    range_ratio = r / avg_range

    avg_volume = volume.rolling(lookback).mean()
    volume_ratio = volume / avg_volume

    midpoint_target = low + 0.5 * r

    out = pd.DataFrame(index=df.index)
    out["range"] = r
    out["close_pos"] = close_pos
    out["avg_range"] = avg_range
    out["range_ratio"] = range_ratio
    out["avg_volume"] = avg_volume
    out["volume_ratio"] = volume_ratio
    out["midpoint_target"] = midpoint_target
    return out


def generate_signals(df, cierre_decil, rango_mult, lookback, hold_max):
    ind = indicators(df, cierre_decil, rango_mult, lookback, hold_max)

    close = df["close"]
    n = len(df)

    cond_close_pos = ind["close_pos"] < cierre_decil
    cond_range = ind["range_ratio"] > rango_mult
    cond_volume = ind["volume_ratio"] > 1.0

    raw_entry = (cond_close_pos & cond_range & cond_volume).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    target = np.nan

    close_vals = close.values
    midpoint_vals = ind["midpoint_target"].values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                target = midpoint_vals[i]
        else:
            bars_in_trade += 1
            hit_target = close_vals[i] >= target
            timed_out = bars_in_trade >= hold_max
            if hit_target or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                target = np.nan

    return entries, exits