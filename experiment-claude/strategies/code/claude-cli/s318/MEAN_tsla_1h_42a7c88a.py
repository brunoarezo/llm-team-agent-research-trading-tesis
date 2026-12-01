import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (50, 150, "int"),
    "q_low": (0.05, 0.35, "float"),
    "ma_fast": (5, 40, "int"),
    "ma_slow": (100, 300, "int"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, vol_lookback, q_low, ma_fast, ma_slow, hold_bars):
    v_rel = df["volume"] / df["volume"].rolling(vol_lookback, min_periods=vol_lookback).median()
    ma_fast_series = df["close"].rolling(ma_fast, min_periods=ma_fast).mean()
    ma_slow_series = df["close"].rolling(ma_slow, min_periods=ma_slow).mean()
    v_rel_threshold = v_rel.rolling(vol_lookback, min_periods=vol_lookback).quantile(q_low)

    out = pd.DataFrame(index=df.index)
    out["v_rel"] = v_rel
    out["v_rel_threshold"] = v_rel_threshold
    out["ma_fast"] = ma_fast_series
    out["ma_slow"] = ma_slow_series
    return out


def generate_signals(df, vol_lookback, q_low, ma_fast, ma_slow, hold_bars):
    ind = indicators(df, vol_lookback, q_low, ma_fast, ma_slow, hold_bars)

    session_date = df.index.normalize()
    bar_pos = pd.Series(np.arange(len(df)), index=df.index).groupby(session_date).rank(method="first")
    bar_count = pd.Series(np.arange(len(df)), index=df.index).groupby(session_date).transform("count")
    not_first_or_last = (bar_pos > 1) & (bar_pos < bar_count)

    contraction = ind["v_rel"] < ind["v_rel_threshold"]
    below_fast = df["close"] < ind["ma_fast"]
    above_slow = df["close"] > ind["ma_slow"]

    entries = contraction & below_fast & above_slow & not_first_or_last
    entries = entries.fillna(False)

    exit_cross = df["close"] > ind["ma_fast"]
    exit_cross = exit_cross.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_cross_arr = exit_cross.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_cross_arr[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits