import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (30, 150, "int"),
    "atr_n": (7, 28, "int"),
    "atr_pct_lookback": (50, 250, "int"),
    "vol_mult": (0.7, 1.1, "float"),
    "hold_max": (20, 120, "int"),
}


def indicators(df, sma_n, atr_n, atr_pct_lookback, vol_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    vol_ratio = atr / close

    vol_median = vol_ratio.rolling(atr_pct_lookback, min_periods=atr_pct_lookback).median()
    vol_threshold = vol_median * vol_mult

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["vol_ratio"] = vol_ratio
    out["vol_median"] = vol_median
    out["vol_threshold"] = vol_threshold
    out["above_sma"] = close > sma
    out["low_vol"] = vol_ratio < vol_threshold
    return out


def generate_signals(df, sma_n, atr_n, atr_pct_lookback, vol_mult, hold_max):
    close = df["close"]
    ind = indicators(df, sma_n, atr_n, atr_pct_lookback, vol_mult, hold_max)

    valid = ind["sma"].notna() & ind["vol_ratio"].notna() & ind["vol_threshold"].notna()

    raw_entry = valid & ind["above_sma"] & ind["low_vol"]
    raw_exit_structure = valid & (~ind["above_sma"])

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_arr = raw_entry.to_numpy()
    exit_struct_arr = raw_exit_structure.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            structure_break = exit_struct_arr[i]
            time_stop = bars_in_trade >= hold_max
            if structure_break or time_stop:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits