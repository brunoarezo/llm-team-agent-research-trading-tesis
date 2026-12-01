import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (60, 300, "int"),
    "pb_window": (8, 48, "int"),
    "pb_min": (0.005, 0.03, "float"),
    "pb_max": (0.03, 0.12, "float"),
    "hold_bars": (4, 24, "int"),
}


def indicators(df, trend_ma, pb_window, pb_min, pb_max, hold_bars):
    close = df["close"]

    ma = close.rolling(trend_ma).mean()
    ma_prev = ma.shift(trend_ma)
    ma_rising = ma > ma_prev

    roll_max = close.rolling(pb_window).max()
    roll_min = close.rolling(pb_window).min()

    pullback_depth = (roll_max - close) / roll_max

    above_ma = close > ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_prev"] = ma_prev
    out["ma_rising"] = ma_rising.astype(float)
    out["roll_max"] = roll_max
    out["roll_min"] = roll_min
    out["pullback_depth"] = pullback_depth
    out["above_ma"] = above_ma.astype(float)
    out["close"] = close
    return out


def generate_signals(df, trend_ma, pb_window, pb_min, pb_max, hold_bars):
    close = df["close"]
    ind = indicators(df, trend_ma, pb_window, pb_min, pb_max, hold_bars)

    trend_ok = ind["above_ma"].astype(bool) & ind["ma_rising"].astype(bool)
    depth = ind["pullback_depth"]
    shallow_pullback = (depth >= pb_min) & (depth <= pb_max)
    not_at_low = close > ind["roll_min"]

    valid = trend_ok & shallow_pullback & not_at_low & ind["ma"].notna() & ind["ma_prev"].notna()

    entries = valid.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    ma_vals = ind["ma"].values
    close_vals = close.values

    for i in entry_idx:
        exit_i = min(i + hold_bars, n - 1)
        hit = False
        for j in range(i + 1, exit_i + 1):
            if not np.isnan(ma_vals[j]) and close_vals[j] < ma_vals[j]:
                exits.iloc[j] = True
                hit = True
                break
        if not hit:
            exits.iloc[exit_i] = True

    return entries, exits