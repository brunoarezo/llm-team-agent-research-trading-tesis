import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "wick_pos": (0.45, 0.85, "float"),
    "wick_mult": (1.0, 4.0, "float"),
    "vol_len": (30, 200, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, lookback, wick_pos, wick_mult, vol_len, hold_bars):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    open_ = df["open"]

    rolling_min_low = low.rolling(lookback, min_periods=lookback).min()
    is_range_low = (low <= rolling_min_low + 1e-12).astype(float)

    rng = (high - low).replace(0, np.nan)
    wick_position = (close - low) / rng

    ret = close.pct_change()
    realized_vol = ret.rolling(vol_len, min_periods=vol_len).std()

    wick_depth = (open_ - low) / close

    sma = close.rolling(lookback, min_periods=lookback).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_min_low"] = rolling_min_low
    out["is_range_low"] = is_range_low
    out["wick_position"] = wick_position
    out["realized_vol"] = realized_vol
    out["wick_depth"] = wick_depth
    out["vol_threshold"] = wick_mult * realized_vol
    out["sma"] = sma
    return out


def generate_signals(df, lookback, wick_pos, wick_mult, vol_len, hold_bars):
    ind = indicators(df, lookback, wick_pos, wick_mult, vol_len, hold_bars)

    low = df["low"]
    close = df["close"]

    is_sweep = low <= ind["rolling_min_low"] + 1e-12
    big_wick_pos = ind["wick_position"] > wick_pos
    big_wick_depth = ind["wick_depth"] > ind["vol_threshold"]

    valid = ind["rolling_min_low"].notna() & ind["realized_vol"].notna() & ind["wick_depth"].notna()

    signal_bar = is_sweep & big_wick_pos & big_wick_depth & valid

    entries = signal_bar.shift(1).fillna(False)
    entries = entries.astype(bool)

    above_sma = close > ind["sma"]
    sma_exit = above_sma.fillna(False)

    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_idx = -1
    n = len(df)
    sma_vals = sma_exit.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if sma_vals[i] or bars_held >= hold_bars:
                exits_vals[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_vals[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits