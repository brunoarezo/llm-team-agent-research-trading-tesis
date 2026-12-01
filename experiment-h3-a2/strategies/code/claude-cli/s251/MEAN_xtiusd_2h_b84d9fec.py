import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pct": (0.05, 0.30, "float"),
    "range_mult": (0.8, 2.0, "float"),
    "range_window": (10, 60, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, close_pct, range_mult, range_window, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    safe_range = bar_range.replace(0.0, np.nan)

    pos = (close - low) / safe_range

    range_ma = bar_range.rolling(window=range_window, min_periods=range_window).mean()

    mid = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["pos"] = pos
    out["range_ma"] = range_ma
    out["mid"] = mid
    out["wide_range"] = bar_range >= (range_mult * range_ma)
    return out


def generate_signals(df, close_pct, range_mult, range_window, hold_max):
    ind = indicators(df, close_pct, range_mult, range_window, hold_max)

    pos = ind["pos"]
    wide_range = ind["wide_range"]
    mid = ind["mid"]
    close = df["close"]

    valid = (df["high"] - df["low"]) > 0

    entries_raw = valid & wide_range.fillna(False) & (pos <= close_pct)
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_mid = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            target_hit = close.iloc[i] > entry_mid
            time_hit = bars_held >= hold_max
            if target_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_mid = np.nan
                continue

        if (not in_position) and entries_raw.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_mid = mid.iloc[i]

    return entries, exits