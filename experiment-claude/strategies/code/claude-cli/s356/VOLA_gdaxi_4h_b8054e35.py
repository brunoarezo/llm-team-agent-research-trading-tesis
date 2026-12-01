import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (5, 20, "int"),
    "n_slow": (20, 60, "int"),
    "ratio_in": (1.1, 2.0, "float"),
    "buffer_atr": (0.1, 0.6, "float"),
    "hold_max": (3, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, n_fast, n_slow, ratio_in, buffer_atr, hold_max):
    n_fast = int(n_fast)
    n_slow = int(n_slow)
    hold_max = int(hold_max)

    tr = _true_range(df)

    atr_fast = tr.rolling(n_fast, min_periods=n_fast).mean()
    atr_slow = tr.rolling(n_slow, min_periods=n_slow).mean()

    atr_ratio = atr_fast / atr_slow

    range_bar = df["high"] - df["low"]
    range_prev = range_bar.shift(1)
    range_contracting = range_bar < range_prev

    low_fast = df["low"].rolling(n_fast, min_periods=n_fast).min()
    low_fast_prev = low_fast.shift(1)
    floor_level = low_fast_prev + buffer_atr * atr_slow

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_fast"] = atr_fast
    out["atr_slow"] = atr_slow
    out["atr_ratio"] = atr_ratio
    out["range_bar"] = range_bar
    out["range_prev"] = range_prev
    out["range_contracting"] = range_contracting.astype(float)
    out["low_fast_prev"] = low_fast_prev
    out["floor_level"] = floor_level

    return out


def generate_signals(df, n_fast, n_slow, ratio_in, buffer_atr, hold_max):
    n_fast = int(n_fast)
    n_slow = int(n_slow)
    hold_max = int(hold_max)

    ind = indicators(df, n_fast, n_slow, ratio_in, buffer_atr, hold_max)

    atr_ratio = ind["atr_ratio"]
    range_contracting = ind["range_contracting"] > 0.5
    floor_level = ind["floor_level"]

    cond_expansion = atr_ratio > ratio_in
    cond_contraction = range_contracting
    cond_above_floor = df["close"] > floor_level

    raw_entry = cond_expansion & cond_contraction & cond_above_floor
    raw_entry = raw_entry.fillna(False)

    valid = atr_ratio.notna() & floor_level.notna() & ind["range_prev"].notna()
    raw_entry = raw_entry & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].values
    atr_ratio_vals = atr_ratio.values
    low_fast_prev_vals = ind["low_fast_prev"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1
    invalidation_level = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                invalidation_level = low_fast_prev_vals[i]
        else:
            bars_held = i - entry_idx
            ratio_now = atr_ratio_vals[i]

            cond_normalized = (not np.isnan(ratio_now)) and (ratio_now < 1.0)
            cond_timeout = bars_held >= hold_max
            cond_invalid = (not np.isnan(invalidation_level)) and (close_vals[i] < invalidation_level)

            if cond_normalized or cond_timeout or cond_invalid:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                invalidation_level = np.nan

    return entries, exits