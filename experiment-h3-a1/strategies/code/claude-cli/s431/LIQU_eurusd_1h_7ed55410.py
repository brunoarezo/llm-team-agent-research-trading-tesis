import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "level_step": (0.002, 0.02, "float"),
    "pierce_pips": (2.0, 15.0, "float"),
    "lookback": (6, 60, "int"),
    "hold_bars": (1, 12, "int"),
}


def _level_below(prev_close, level_step):
    return np.floor(prev_close / level_step) * level_step


def indicators(df, level_step, pierce_pips, lookback, hold_bars):
    pip = 0.0001
    prev_close = df["close"].shift(1)
    level = pd.Series(_level_below(prev_close.values, level_step), index=df.index)

    pierce_amount = (level - df["low"]) / pip  # pips below level
    reclaim_amount = (df["close"] - level) / pip  # pips above level (close vs level)

    rolling_min_low = df["low"].rolling(window=lookback, min_periods=lookback).min()
    is_lowest = df["low"] <= rolling_min_low + 1e-12

    pierced = pierce_amount >= pierce_pips
    reclaimed = df["close"] > level

    out = pd.DataFrame(index=df.index)
    out["level"] = level
    out["pierce_amount_pips"] = pierce_amount
    out["reclaim_amount_pips"] = reclaim_amount
    out["rolling_min_low"] = rolling_min_low
    out["is_lowest"] = is_lowest.astype(float)
    out["pierced"] = pierced.astype(float)
    out["reclaimed"] = reclaimed.astype(float)
    out["exit_threshold"] = level + pierce_pips * 2 * pip

    return out


def generate_signals(df, level_step, pierce_pips, lookback, hold_bars):
    pip = 0.0001
    ind = indicators(df, level_step, pierce_pips, lookback, hold_bars)

    entry_condition = (
        (ind["pierced"] > 0)
        & (ind["reclaimed"] > 0)
        & (ind["is_lowest"] > 0)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    exit_target = np.nan

    entry_condition_vals = entry_condition.values
    exit_threshold_vals = ind["exit_threshold"].values
    close_vals = df["close"].values

    for i in range(n):
        if not in_position:
            if entry_condition_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                exit_target = exit_threshold_vals[i]
        else:
            bars_held = i - entry_idx
            hit_target = close_vals[i] > exit_target
            timed_out = bars_held >= hold_bars
            if hit_target or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                exit_target = np.nan

    return entries, exits