import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_rango": (1.0, 3.0, "float"),
    "n_min": (8, 60, "int"),
    "frac_cola": (0.4, 0.8, "float"),
    "k_tics": (1.0, 2.5, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, k_rango, n_min, frac_cola, k_tics, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=20, min_periods=20).mean()

    true_range = high - low

    rolling_min_low = low.rolling(window=n_min, min_periods=n_min).min()
    is_new_low = (low <= rolling_min_low) & rolling_min_low.notna()

    bar_range = (high - low).replace(0, np.nan)
    lower_tail = close - low
    lower_tail_frac = lower_tail / bar_range

    median_volume = volume.rolling(window=96, min_periods=96).median()
    volume_ratio = volume / median_volume

    range_vs_atr = true_range / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["true_range"] = true_range
    out["range_vs_atr"] = range_vs_atr
    out["rolling_min_low"] = rolling_min_low
    out["is_new_low"] = is_new_low.astype(float)
    out["lower_tail_frac"] = lower_tail_frac
    out["median_volume"] = median_volume
    out["volume_ratio"] = volume_ratio

    return out


def generate_signals(df, k_rango, n_min, frac_cola, k_tics, hold_bars):
    ind = indicators(df, k_rango, n_min, frac_cola, k_tics, hold_bars)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    cond_range = ind["range_vs_atr"] >= k_rango
    cond_new_low = ind["is_new_low"] >= 0.5
    cond_tail = ind["lower_tail_frac"] >= frac_cola
    cond_volume = ind["volume_ratio"] >= k_tics

    valid = (
        ind["atr"].notna()
        & ind["rolling_min_low"].notna()
        & ind["median_volume"].notna()
    )

    entry_signal = cond_range & cond_new_low & cond_tail & cond_volume & valid
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    entry_vals = entry_signal.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                entry_high = high_vals[i]
                entry_low = low_vals[i]
        else:
            bars_held = i - entry_idx
            hit_target = close_vals[i] > entry_high
            hit_stop = close_vals[i] < entry_low
            hit_time = bars_held >= hold_bars

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                entry_low = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits