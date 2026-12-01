import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 45, "int"),
    "rebote_frac": (0.4, 0.9, "float"),
    "actividad_mult": (0.8, 2.5, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, lookback, rebote_frac, actividad_mult, hold_bars):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    prior_min_low = low.shift(1).rolling(window=lookback, min_periods=lookback).min()
    swept = low < prior_min_low
    recovered_above = close > prior_min_low

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    median_vol_50 = volume.shift(1).rolling(window=50, min_periods=50).median()
    vol_activity_ratio = volume / median_vol_50

    out = pd.DataFrame(index=df.index)
    out["prior_min_low"] = prior_min_low
    out["swept"] = swept.astype(float)
    out["recovered_above"] = recovered_above.astype(float)
    out["close_pos_in_range"] = close_pos_in_range
    out["vol_activity_ratio"] = vol_activity_ratio
    out["rebote_frac_threshold"] = rebote_frac
    out["actividad_mult_threshold"] = actividad_mult

    return out


def generate_signals(df, lookback, rebote_frac, actividad_mult, hold_bars):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    prior_min_low = low.shift(1).rolling(window=lookback, min_periods=lookback).min()

    bar_range = high - low
    rebound_level = low + rebote_frac * bar_range

    median_vol_50 = volume.shift(1).rolling(window=50, min_periods=50).median()

    swept_and_recovered = (
        (low < prior_min_low)
        & (close > prior_min_low)
        & (close > rebound_level)
    )

    activity_ok = volume > (median_vol_50 * actividad_mult)

    signal_bar = swept_and_recovered & activity_ok & prior_min_low.notna() & median_vol_50.notna()

    entries = signal_bar.shift(1, fill_value=False)

    n = len(df)
    exit_time = pd.Series(False, index=df.index)
    exit_break = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    low_vals = low.values
    close_vals = close.values

    exit_time_arr = np.zeros(n, dtype=bool)
    exit_break_arr = np.zeros(n, dtype=bool)

    for i in entry_idx:
        low_ref = low_vals[i - 1] if i - 1 >= 0 else np.nan

        target_exit = i + hold_bars
        early_exit_idx = None

        for j in range(i, min(target_exit, n - 1) + 1):
            if close_vals[j] < low_ref:
                early_exit_idx = j
                break

        if early_exit_idx is not None:
            exit_break_arr[early_exit_idx] = True
        else:
            if target_exit < n:
                exit_time_arr[target_exit] = True
            else:
                exit_time_arr[n - 1] = True

    exits = pd.Series(exit_time_arr | exit_break_arr, index=df.index)

    return entries, exits