import pandas as pd
import numpy as np

PARAM_SPACE = {
    "wick_ratio": (0.3, 0.8, "float"),
    "lookback": (8, 60, "int"),
    "vol_mult": (1.0, 2.5, "float"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, wick_ratio, lookback, vol_mult, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = (high - low).replace(0, np.nan)

    lower_wick = np.minimum(open_, close) - low
    lower_wick_frac = lower_wick / rng

    close_pos = (close - low) / rng

    rolling_low = low.rolling(lookback, min_periods=lookback).min()
    is_lowest = (low <= rolling_low)

    vol_median = volume.rolling(lookback, min_periods=lookback).median()
    vol_ratio = volume / vol_median.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["lower_wick_frac"] = lower_wick_frac
    out["close_pos"] = close_pos
    out["rolling_low"] = rolling_low
    out["is_lowest"] = is_lowest.astype(float)
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, wick_ratio, lookback, vol_mult, hold_bars):
    ind = indicators(df, wick_ratio, lookback, vol_mult, hold_bars)

    cond_wick = ind["lower_wick_frac"] > wick_ratio
    cond_close_pos = ind["close_pos"] > (2.0 / 3.0)
    cond_lowest = ind["is_lowest"] > 0.5
    cond_vol = ind["vol_ratio"] > vol_mult

    entries = (cond_wick & cond_close_pos & cond_lowest & cond_vol).fillna(False)

    signal_high = df["high"].where(entries)
    active_signal_high = signal_high.ffill(limit=hold_bars)

    exits = (df["close"] > active_signal_high).fillna(False)

    bars_since_entry = pd.Series(np.nan, index=df.index)
    last_entry_pos = None
    bars_since_vals = np.full(len(df), np.inf)
    entry_positions = np.flatnonzero(entries.to_numpy())
    pos_idx = np.arange(len(df))
    for ep in entry_positions:
        dist = pos_idx - ep
        mask = (dist >= 0) & (dist <= hold_bars)
        bars_since_vals[mask] = np.minimum(bars_since_vals[mask], dist[mask])
    timeout_exit = bars_since_vals == hold_bars

    exits = exits | pd.Series(timeout_exit, index=df.index)
    exits = exits & (~entries)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits