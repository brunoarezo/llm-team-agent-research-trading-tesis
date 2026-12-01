import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_sigma": (20, 150, "int"),
    "k_caida": (1.0, 3.5, "float"),
    "hora_ini": (6, 20, "int"),
    "hold_bars": (2, 14, "int"),
}


def indicators(df, vent_sigma, k_caida, hora_ini, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    sigma = ret.rolling(window=vent_sigma, min_periods=vent_sigma).std()

    rng = (high - low)
    midpoint = low + 0.5 * rng
    recovery = close - midpoint

    drop_norm = ret / sigma.replace(0.0, np.nan)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "ret": ret,
            "sigma": sigma,
            "drop_norm": drop_norm,
            "recovery": recovery,
            "hour": hour,
            "high": high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vent_sigma, k_caida, hora_ini, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    sigma = ret.rolling(window=vent_sigma, min_periods=vent_sigma).std()

    hour = pd.Series(df.index.hour, index=df.index)
    rng = (high - low)
    midpoint = low + 0.5 * rng

    cond_window = (hour >= hora_ini) & (hour <= hora_ini + 3)
    cond_drop = ret < (-k_caida * sigma)
    cond_recovery = close > midpoint

    cond_window = cond_window.fillna(False)
    cond_drop = cond_drop.fillna(False)
    cond_recovery = cond_recovery.fillna(False)

    sig_window = cond_window.shift(1).fillna(False)
    sig_drop = cond_drop.shift(1).fillna(False)
    sig_recovery = cond_recovery.shift(1).fillna(False)
    sig_high = high.shift(1)

    raw_entries = (sig_window & sig_drop & sig_recovery).to_numpy()
    close_arr = close.to_numpy()
    sig_high_arr = sig_high.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    target_high = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            hit_target = (not np.isnan(target_high)) and (close_arr[i] > target_high)
            time_out = bars_since_entry >= hold_bars
            if hit_target or time_out:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
                target_high = np.nan
            continue

        if raw_entries[i]:
            entries[i] = True
            in_position = True
            bars_since_entry = 0
            target_high = sig_high_arr[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s