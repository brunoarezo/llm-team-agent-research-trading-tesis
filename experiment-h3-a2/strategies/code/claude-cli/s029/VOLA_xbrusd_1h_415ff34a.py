import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k1": (1.2, 4.0, "float"),
    "close_frac": (0.2, 0.6, "float"),
    "m": (5, 60, "int"),
    "h": (2, 30, "int"),
    "k2": (0.5, 3.0, "float"),
}


def indicators(df, k1, close_frac, m, h, k2):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    avg_range24 = bar_range.rolling(window=24, min_periods=24).mean()

    denom = bar_range.replace(0, np.nan)
    close_pos = (close - low) / denom

    rolling_min_low = low.rolling(window=m, min_periods=m).min()
    is_sweep_low = (low <= rolling_min_low)

    range_ratio = bar_range / avg_range24

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range24"] = avg_range24
    out["close_pos"] = close_pos
    out["rolling_min_low"] = rolling_min_low
    out["is_sweep_low"] = is_sweep_low.astype(float)
    out["range_ratio"] = range_ratio
    return out


def generate_signals(df, k1, close_frac, m, h, k2):
    ind = indicators(df, k1, close_frac, m, h, k2)

    close = df["close"]
    low = df["low"]

    lower_bound = 0.5 - close_frac / 2.0
    upper_bound = 0.5 + close_frac / 2.0

    extreme_range = ind["range_ratio"] > k1
    centered_close = (ind["close_pos"] >= lower_bound) & (ind["close_pos"] <= upper_bound)
    sweep_low = ind["is_sweep_low"] > 0.5

    raw_entry = (
        extreme_range
        & centered_close
        & sweep_low
        & ind["avg_range24"].notna()
        & ind["close_pos"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    low_vals = low.values
    raw_entry_vals = raw_entry.values
    avg_range_vals = ind["avg_range24"].values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_low = np.nan
    entry_avg_range = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_low = low_vals[i]
                entry_avg_range = avg_range_vals[i]
        else:
            bars_held = i - entry_idx
            profit = close_vals[i] - entry_price
            hit_target = (not np.isnan(entry_avg_range)) and (profit > k2 * entry_avg_range)
            hit_stop = low_vals[i] < entry_low
            hit_time = bars_held >= h

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_low = np.nan
                entry_avg_range = np.nan

    return entries, exits