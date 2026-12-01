import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (15, 60, "int"),
    "range_mult": (1.2, 3.0, "float"),
    "hold_bars": (1, 8, "int"),
    "stop_atr": (0.3, 2.5, "float"),
}


def indicators(df, lookback, range_mult, hold_bars, stop_atr):
    out = pd.DataFrame(index=df.index)

    rng = df["high"] - df["low"]
    median_rng = rng.rolling(lookback).median()
    out["range"] = rng
    out["median_range"] = median_rng
    out["range_ratio"] = rng / median_rng

    rng_safe = rng.replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / rng_safe
    out["close_pos"] = close_pos

    out["capitulation_bar"] = (out["range_ratio"] > range_mult) & (close_pos < (1.0 / 3.0))

    low_prev = df["low"].shift(1)
    vol_prev = df["volume"].shift(1)
    out["low_not_extended"] = df["low"] >= low_prev
    out["volume_declining"] = df["volume"] < vol_prev

    prev_tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = prev_tr.rolling(20).mean()

    cap_flag_prev = out["capitulation_bar"].shift(1).fillna(False)
    confirm_bar = cap_flag_prev & out["low_not_extended"] & out["volume_declining"]
    out["confirm_bar"] = confirm_bar

    out["trigger_high"] = df["high"].shift(2)
    out["trigger_stop_level"] = df["low"].shift(1) - stop_atr * out["atr"].shift(1)

    return out


def generate_signals(df, lookback, range_mult, hold_bars, stop_atr):
    ind = indicators(df, lookback, range_mult, hold_bars, stop_atr)

    trigger = ind["confirm_bar"].shift(1).fillna(False)

    entries = trigger.copy()
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    target_level = ind["trigger_high"]
    stop_level = ind["trigger_stop_level"]

    entry_idx = np.flatnonzero(entries.to_numpy())

    for idx in entry_idx:
        target = target_level.iloc[idx]
        stop = stop_level.iloc[idx]
        exit_i = min(idx + hold_bars, n - 1)

        for j in range(idx + 1, min(idx + hold_bars, n - 1) + 1):
            hit_target = (not pd.isna(target)) and (df["high"].iloc[j] >= target)
            hit_stop = (not pd.isna(stop)) and (df["low"].iloc[j] <= stop)
            if hit_target or hit_stop:
                exit_i = j
                break

        exits.iloc[exit_i] = True

    return entries, exits