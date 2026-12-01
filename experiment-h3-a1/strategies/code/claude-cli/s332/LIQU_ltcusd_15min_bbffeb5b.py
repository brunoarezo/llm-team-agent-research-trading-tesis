import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (10, 40, "int"),
    "k_rango": (1.2, 3.0, "float"),
    "n_imp": (3, 12, "int"),
    "k_caida": (0.5, 2.5, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, n_atr, k_rango, n_imp, k_caida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    bar_range = high - low
    range_ratio = bar_range / atr

    cum_ret = close.pct_change(n_imp)
    drawdown_threshold = -k_caida * (atr / close.shift(n_imp))

    close_pos_in_range = (close - low) / bar_range.replace(0, np.nan)

    mid_range = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["cum_ret"] = cum_ret
    out["drawdown_threshold"] = drawdown_threshold
    out["close_pos_in_range"] = close_pos_in_range
    out["mid_range"] = mid_range
    return out


def generate_signals(df, n_atr, k_rango, n_imp, k_caida, hold_max):
    ind = indicators(df, n_atr, k_rango, n_imp, k_caida, hold_max)

    close = df["close"]
    low = df["low"]
    high = df["high"]
    atr = ind["atr"]

    range_expansion = ind["range_ratio"] > k_rango
    fall_condition = ind["cum_ret"] < ind["drawdown_threshold"]
    close_at_low = ind["close_pos_in_range"] <= 0.10

    valid = atr.notna() & ind["bar_range"].notna() & (ind["bar_range"] > 0)

    entries = range_expansion & fall_condition & close_at_low & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    k_obj = 1.0  # fixed target multiplier relative to entry-bar mid-range (part of exit rule spec)

    entry_idx = np.flatnonzero(entries.to_numpy())

    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    atr_vals = atr.to_numpy()
    mid_vals = ind["mid_range"].to_numpy()

    in_position = False
    entry_i = -1
    entry_low = np.nan
    entry_mid = np.nan
    entry_atr = np.nan

    entry_set = set(entry_idx.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set and not np.isnan(atr_vals[i]):
                in_position = True
                entry_i = i
                entry_low = low_vals[i]
                entry_mid = mid_vals[i]
                entry_atr = atr_vals[i]
            continue

        bars_held = i - entry_i
        target_level = entry_mid + k_obj * entry_atr
        stop_level = entry_low - 0.5 * entry_atr

        hit_target = close_vals[i] > target_level
        hit_time = bars_held >= hold_max
        hit_stop = close_vals[i] < stop_level

        if hit_target or hit_time or hit_stop:
            exits.iloc[i] = True
            in_position = False
            entry_i = -1

    return entries, exits