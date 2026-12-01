import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "k": (1.1, 2.5, "float"),
    "close_pos": (0.5, 0.85, "float"),
    "min_hold": (1, 8, "int"),
    "hold_max": (10, 40, "int"),
}


def indicators(df, n, k, close_pos, min_hold, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = (high - low) / close
    rng_sma = rng.rolling(window=n, min_periods=n).mean()
    rng_ratio = rng / rng_sma

    span = (high - low).replace(0, np.nan)
    close_loc = (close - low) / span
    close_loc = close_loc.fillna(0.0)

    out = pd.DataFrame(index=df.index)
    out["range_norm"] = rng
    out["range_sma"] = rng_sma
    out["range_ratio"] = rng_ratio
    out["close_loc"] = close_loc
    return out


def generate_signals(df, n, k, close_pos, min_hold, hold_max):
    ind = indicators(df, n, k, close_pos, min_hold, hold_max)

    range_norm = ind["range_norm"]
    range_sma = ind["range_sma"]
    close_loc = ind["close_loc"]

    entry_cond = (range_norm > k * range_sma) & (close_loc > close_pos)
    entry_cond = entry_cond.fillna(False)

    exit_cond_raw = (range_norm < range_sma).fillna(False)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    entry_vals = entry_cond.to_numpy()
    exit_raw_vals = exit_cond_raw.to_numpy()
    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    for i in range(n_bars):
        if in_position:
            bars_since_entry += 1
            normal_and_min_hold = exit_raw_vals[i] and (bars_since_entry >= min_hold)
            max_hold_reached = bars_since_entry >= hold_max
            if normal_and_min_hold or max_hold_reached:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits