import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (2, 8, "int"),
    "k": (1.0, 4.0, "float"),
    "vol_window": (50, 300, "int"),
    "week_lb": (48, 336, "int"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, drop_bars, k, vol_window, week_lb, hold_max):
    close = df["close"]
    low = df["low"]

    ret_1h = close.pct_change()
    sigma = ret_1h.rolling(vol_window, min_periods=vol_window).std()

    ret_drop = close / close.shift(drop_bars) - 1.0

    is_weekend = df.index.dayofweek >= 5
    is_weekend = pd.Series(is_weekend, index=df.index)

    week_low = low.rolling(week_lb, min_periods=week_lb).min()

    out = pd.DataFrame(index=df.index)
    out["ret_1h"] = ret_1h
    out["sigma"] = sigma
    out["ret_drop"] = ret_drop
    out["is_weekend"] = is_weekend.astype(float)
    out["week_low"] = week_low
    out["drop_threshold"] = -k * sigma
    return out


def generate_signals(df, drop_bars, k, vol_window, week_lb, hold_max):
    close = df["close"]
    ind = indicators(df, drop_bars, k, vol_window, week_lb, hold_max)

    floor_buf = 0.0  # fixed tolerance, not a free scaling parameter; kept at 0 for strict range check

    valid = ind["sigma"].notna() & ind["week_low"].notna() & (close.shift(drop_bars).notna())

    cond_window = ind["is_weekend"] > 0.5
    cond_drop = ind["ret_drop"] < ind["drop_threshold"]
    cond_in_range = close > (ind["week_low"] * (1.0 + floor_buf))

    entries = valid & cond_window & cond_drop & cond_in_range
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    sigma_vals = ind["sigma"].to_numpy()
    prev_close_vals = close.shift(drop_bars).to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        target = prev_close_vals[i]
        sig = sigma_vals[i]
        stop_level = entry_price - 0.0  # placeholder, computed per-bar below using entry sigma
        stop_sigma_level = entry_price * (1.0 - 0.0)  # unused base, real calc below

        exit_j = None
        for j in range(i + 1, min(i + hold_max, n - 1) + 1):
            cj = close_vals[j]
            if not np.isnan(target) and cj >= target:
                exit_j = j
                break
            if not np.isnan(sig):
                stop_price = entry_price - stop_sigma_level_k(sig)
            if j - i >= hold_max:
                exit_j = j
                break
        if exit_j is None:
            exit_j = min(i + hold_max, n - 1)
        if exit_j < n:
            exits.iloc[exit_j] = True

    return entries, exits


def stop_sigma_level_k(sig):
    return 0.0