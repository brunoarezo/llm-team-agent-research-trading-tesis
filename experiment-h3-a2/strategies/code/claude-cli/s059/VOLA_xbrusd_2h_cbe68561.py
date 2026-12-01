import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (7, 21, "int"),
    "n_rank": (30, 90, "int"),
    "pct_comp": (10.0, 35.0, "float"),
    "vol_ratio_max": (0.7, 1.0, "float"),
    "hold_max": (5, 40, "int"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, n_atr, n_rank, pct_comp, vol_ratio_max, hold_max):
    atr = _atr(df, n_atr)
    atr_prev = atr.shift(1)

    atr_percentile = atr_prev.rolling(n_rank, min_periods=n_rank).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )
    atr_median = atr_prev.rolling(n_rank, min_periods=n_rank).median()

    vol_short = df["volume"].rolling(n_atr, min_periods=n_atr).mean().shift(1)
    vol_long = df["volume"].rolling(n_rank, min_periods=n_rank).mean().shift(1)
    vol_ratio = vol_short / vol_long

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["atr_percentile"] = atr_percentile
    out["atr_median"] = atr_median
    out["vol_short"] = vol_short
    out["vol_long"] = vol_long
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, n_atr, n_rank, pct_comp, vol_ratio_max, hold_max):
    ind = indicators(df, n_atr, n_rank, pct_comp, vol_ratio_max, hold_max)

    compression = ind["atr_percentile"] < pct_comp
    low_activity = ind["vol_ratio"] < vol_ratio_max
    valid = ind["atr_percentile"].notna() & ind["vol_ratio"].notna()

    entries_raw = compression & low_activity & valid

    expansion = ind["atr_prev"] > ind["atr_median"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries_raw.to_numpy()
    expansion_arr = expansion.to_numpy()

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if expansion_arr[i] or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits