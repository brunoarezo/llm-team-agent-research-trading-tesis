import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 60, "int"),
    "hold_bars": (4, 40, "int"),
}


def indicators(df, ma_len, hold_bars):
    close = df["close"]
    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    is_weekend = weekday.isin([5, 6])

    below_ma = close < ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["is_weekend"] = is_weekend.astype(float)
    out["below_ma"] = below_ma.astype(float)
    out["dist_to_ma"] = close - ma
    return out


def generate_signals(df, ma_len, hold_bars):
    close = df["close"]
    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    is_weekend = weekday.isin([5, 6])

    below_ma = close < ma

    entries = (is_weekend & below_ma).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    above_ma = (close > ma).fillna(False).to_numpy()
    entries_arr = entries.to_numpy()

    entry_idx = -1
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if entry_idx >= 0:
            bars_since_entry = i - entry_idx
            if bars_since_entry >= hold_bars or above_ma[i]:
                exits_arr[i] = True
                entry_idx = -1
                continue
        if entries_arr[i]:
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits