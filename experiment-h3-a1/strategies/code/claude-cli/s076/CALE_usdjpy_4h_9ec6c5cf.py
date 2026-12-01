import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (10, 60, "int"),
    "hold_bars": (4, 20, "int"),
}


def indicators(df, trend_ma, hold_bars):
    ma = df["close"].rolling(window=trend_ma, min_periods=trend_ma).mean()
    above_ma = (df["close"] > ma).astype(int)

    is_monday = pd.Series(df.index.dayofweek == 0, index=df.index)
    prev_is_monday = is_monday.shift(1).fillna(False).astype(bool)
    week_start_bar = is_monday & (~prev_is_monday)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["above_ma"] = above_ma
    out["week_start_bar"] = week_start_bar.astype(int)
    return out


def generate_signals(df, trend_ma, hold_bars):
    ma = df["close"].rolling(window=trend_ma, min_periods=trend_ma).mean()
    above_ma = df["close"] > ma

    dayofweek = pd.Series(df.index.dayofweek, index=df.index)
    is_monday = dayofweek == 0
    prev_is_monday = is_monday.shift(1).fillna(False).astype(bool)
    week_start_bar = is_monday & (~prev_is_monday)

    entries = week_start_bar & above_ma

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_below_ma = (~above_ma).to_numpy()

    for i in entry_idx:
        target = i + hold_bars
        exit_pos = None
        j = i + 1
        limit = min(target, n - 1)
        while j <= limit:
            if close_below_ma[j]:
                exit_pos = j
                break
            j += 1
        if exit_pos is None:
            exit_pos = min(target, n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits