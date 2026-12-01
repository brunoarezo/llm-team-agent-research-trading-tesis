import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "banda_win": (60, 300, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "vol_win": (10, 40, "int"),
    "recovery_frac": (0.1, 0.5, "float"),
    "stop_atr": (1.5, 5.0, "float"),
}


def indicators(df, banda_win, k_sigma, vol_win, recovery_frac, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma = close.rolling(banda_win, min_periods=banda_win).mean()
    std = close.rolling(banda_win, min_periods=banda_win).std()
    lower_band = sma - k_sigma * std

    vol_median = volume.rolling(vol_win, min_periods=vol_win).median()

    bar_range = (high - low).replace(0, np.nan)
    recovery_level = low + recovery_frac * bar_range

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["vol_median"] = vol_median
    out["recovery_level"] = recovery_level
    out["atr"] = atr
    out["dist_to_band"] = close - lower_band
    return out


def generate_signals(df, banda_win, k_sigma, vol_win, recovery_frac, stop_atr):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, banda_win, k_sigma, vol_win, recovery_frac, stop_atr)

    below_band = close < ind["lower_band"]
    exhausted_volume = df["volume"] < ind["vol_median"]
    recovered_bar = close > ind["recovery_level"]

    entries = below_band & exhausted_volume & recovered_bar
    entries = entries.fillna(False)

    valid = ind["sma"].notna() & ind["atr"].notna()
    entries = entries & valid

    back_to_mean = close > ind["sma"]

    entry_low = low.where(entries).ffill()
    stop_level = entry_low - stop_atr * ind["atr"]
    stop_hit = close < stop_level

    hold_max = banda_win // 6
    if hold_max < 5:
        hold_max = 5

    bars_since_entry = pd.Series(np.nan, index=df.index)
    last_entry_pos = None
    positions = np.arange(len(df))
    entry_positions = positions[entries.values]
    entry_idx_arr = np.full(len(df), -1, dtype=np.int64)
    last_pos = -1
    for i in range(len(df)):
        if entries.iloc[i]:
            last_pos = i
        entry_idx_arr[i] = last_pos
    bars_held = np.where(entry_idx_arr >= 0, positions - entry_idx_arr, 0)
    time_exit = pd.Series(bars_held >= hold_max, index=df.index) & (entry_idx_arr >= 0)

    exits = (back_to_mean | stop_hit | time_exit).fillna(False)
    exits = exits & valid

    return entries, exits