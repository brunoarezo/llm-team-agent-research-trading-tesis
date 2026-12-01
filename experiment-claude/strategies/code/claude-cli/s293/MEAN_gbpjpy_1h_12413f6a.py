import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "vol_lookback": (10, 40, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, atr_n, k_atr, vol_lookback, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    close_t1 = close.shift(1)
    close_t2 = close.shift(2)

    down_streak = (close < close_t1) & (close_t1 < close_t2)
    displacement = close_t2 - close
    displacement_threshold = k_atr * atr

    bar_range = high - low
    max_range_recent = bar_range.rolling(vol_lookback, min_periods=vol_lookback).max()
    is_not_widest_bar = bar_range < max_range_recent

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["displacement"] = displacement
    out["displacement_threshold"] = displacement_threshold
    out["bar_range"] = bar_range
    out["max_range_recent"] = max_range_recent
    out["down_streak"] = down_streak.astype(float)
    out["is_not_widest_bar"] = is_not_widest_bar.astype(float)
    out["close_t1"] = close_t1

    return out


def generate_signals(df, atr_n, k_atr, vol_lookback, hold_max):
    ind = indicators(df, atr_n, k_atr, vol_lookback, hold_max)

    entry_condition = (
        ind["down_streak"].astype(bool)
        & (ind["displacement"] > ind["displacement_threshold"])
        & ind["is_not_widest_bar"].astype(bool)
        & ind["atr"].notna()
        & ind["max_range_recent"].notna()
    )

    close = df["close"]
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_close_t1 = np.nan

    entry_positions = np.where(entry_condition.values)[0]
    entry_set = set(entry_positions.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
                entry_close_t1 = ind["close_t1"].iat[i]
        else:
            bars_held = i - entry_idx
            recovered = close.iat[i] > entry_close_t1
            time_stop = bars_held >= hold_max
            if recovered or time_stop:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1
                entry_close_t1 = np.nan

    return entries, exits