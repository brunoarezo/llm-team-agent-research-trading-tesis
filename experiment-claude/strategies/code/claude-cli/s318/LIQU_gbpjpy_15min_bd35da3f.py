import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (5, 30, "int"),
    "range_mult": (1.0, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "atr_period": (7, 21, "int"),
}


def indicators(df, n_lookback, range_mult, hold_bars, stop_atr, atr_period):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    prev_min = low.shift(1).rolling(window=n_lookback, min_periods=n_lookback).min()

    bar_range = high - low
    median_range = bar_range.rolling(window=96, min_periods=96).median()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    sweep = (low < prev_min) & (close > prev_min)
    range_expansion = bar_range > (range_mult * median_range)

    out = pd.DataFrame(index=df.index)
    out["prev_min"] = prev_min
    out["bar_range"] = bar_range
    out["median_range"] = median_range
    out["atr"] = atr
    out["sweep"] = sweep
    out["range_expansion"] = range_expansion

    return out


def generate_signals(df, n_lookback, range_mult, hold_bars, stop_atr, atr_period):
    ind = indicators(df, n_lookback, range_mult, hold_bars, stop_atr, atr_period)

    entries = (ind["sweep"] & ind["range_expansion"]).fillna(False)

    entry_high = df["high"].where(entries)
    entry_low = df["low"].where(entries)
    entry_atr = ind["atr"].where(entries)

    entry_high_ffill = entry_high.ffill()
    entry_low_ffill = entry_low.ffill()
    entry_atr_ffill = entry_atr.ffill()

    entry_idx_pos = pd.Series(np.arange(len(df)), index=df.index).where(entries).ffill()
    bars_since_entry = pd.Series(np.arange(len(df)), index=df.index) - entry_idx_pos

    close = df["close"]

    target_hit = close > entry_high_ffill
    stop_hit = close < (entry_low_ffill - stop_atr * entry_atr_ffill)
    time_hit = bars_since_entry >= hold_bars

    has_active_entry = entry_idx_pos.notna()

    exits = (has_active_entry & (target_hit | stop_hit | time_hit)).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits