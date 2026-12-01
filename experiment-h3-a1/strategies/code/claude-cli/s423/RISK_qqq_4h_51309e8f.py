import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (8, 50, "int"),
    "range_pos": (0.03, 0.3, "float"),
    "vol_mult": (0.8, 2.2, "float"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, lookback, range_pos, vol_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    roll_min_low = low.rolling(lookback).min()
    roll_max_high = high.rolling(lookback).max()
    range_width = roll_max_high - roll_min_low
    low_zone_level = roll_min_low + range_pos * range_width

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr3 = tr.rolling(3).mean()
    tr_median = tr.rolling(lookback).median()

    sma_close = close.rolling(lookback).mean()

    out = pd.DataFrame(index=df.index)
    out["roll_min_low"] = roll_min_low
    out["roll_max_high"] = roll_max_high
    out["low_zone_level"] = low_zone_level
    out["atr3"] = atr3
    out["tr_median"] = tr_median
    out["vol_ratio"] = atr3 / tr_median
    out["sma_close"] = sma_close
    out["close"] = close

    return out


def generate_signals(df, lookback, range_pos, vol_mult, hold_bars):
    ind = indicators(df, lookback, range_pos, vol_mult, hold_bars)
    close = df["close"]

    valid = (
        ind["roll_min_low"].notna()
        & ind["roll_max_high"].notna()
        & ind["atr3"].notna()
        & ind["tr_median"].notna()
        & ind["sma_close"].notna()
    )

    in_low_zone = close <= ind["low_zone_level"]
    vol_expanded = ind["vol_ratio"] > vol_mult

    entries = valid & in_low_zone & vol_expanded
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    sma_vals = ind["sma_close"].to_numpy()
    close_vals = close.to_numpy()

    for i in entry_idx:
        time_exit = i + hold_bars
        exit_pos = None
        upper_bound = min(time_exit, n - 1)
        for j in range(i + 1, upper_bound + 1):
            if not np.isnan(sma_vals[j]) and close_vals[j] > sma_vals[j]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = time_exit
        if exit_pos <= n - 1:
            exits.iloc[exit_pos] = True

    return entries, exits