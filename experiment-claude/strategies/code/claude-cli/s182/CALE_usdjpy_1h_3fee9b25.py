import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_atr": (0.15, 1.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 40, "int"),
    "no_extend_gap": (0, 1, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, gap_atr, atr_n, hold_bars, no_extend_gap):
    atr = _atr(df, atr_n)

    is_new_week = df.index.to_series().dt.isocalendar().week.values != pd.Series(
        df.index
    ).shift(1).dt.isocalendar().week.values
    is_new_week = pd.Series(is_new_week, index=df.index).fillna(False)

    prev_close_friday = df["close"].shift(1).where(is_new_week).ffill()

    gap = prev_close_friday - df["open"]
    gap_threshold = gap_atr * atr
    gap_down = gap > gap_threshold

    bar_not_extending = df["close"] >= df["open"]

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["is_new_week"] = is_new_week.astype(float)
    out["prev_close_friday"] = prev_close_friday
    out["gap"] = gap
    out["gap_threshold"] = gap_threshold
    out["gap_down"] = gap_down.astype(float)
    out["bar_not_extending"] = bar_not_extending.astype(float)
    return out


def generate_signals(df, gap_atr, atr_n, hold_bars, no_extend_gap):
    ind = indicators(df, gap_atr, atr_n, hold_bars, no_extend_gap)

    is_new_week = ind["is_new_week"].astype(bool)
    gap_down = ind["gap_down"].astype(bool)
    bar_not_extending = ind["bar_not_extending"].astype(bool)
    prev_close_friday = ind["prev_close_friday"]

    require_no_extend = bool(no_extend_gap)

    if require_no_extend:
        entry_condition = is_new_week & gap_down & bar_not_extending
    else:
        entry_condition = is_new_week & gap_down

    entries = entry_condition.fillna(False)
    entries = entries & ind["atr"].notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    close_vals = df["close"].values
    pcf_vals = prev_close_friday.values

    for i in entry_idx:
        target = pcf_vals[i]
        exit_i = None
        max_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, max_j + 1):
            if not np.isnan(target) and close_vals[j] >= target:
                exit_i = j
                break
        if exit_i is None:
            exit_i = max_j
        if exit_i < n:
            exits.iloc[exit_i] = True

    return entries, exits