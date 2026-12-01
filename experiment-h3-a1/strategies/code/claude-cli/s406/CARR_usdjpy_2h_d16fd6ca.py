import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (20, 150, "int"),
    "pull_len": (4, 20, "int"),
    "pull_frac": (0.3, 1.5, "float"),
    "hold_bars": (4, 30, "int"),
}


def indicators(df, ma_len, pull_len, pull_frac, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_len).mean()
    ma_prev = ma.shift(ma_len)
    ma_slope = ma - ma_prev

    roll_max = high.rolling(pull_len).max()
    roll_min = low.rolling(pull_len).min()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(pull_len).mean()

    pullback_level = roll_max - pull_frac * atr
    low_prev = low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_slope"] = ma_slope
    out["roll_max"] = roll_max
    out["roll_min"] = roll_min
    out["atr"] = atr
    out["pullback_level"] = pullback_level
    out["close"] = close
    out["low_prev"] = low_prev
    return out


def generate_signals(df, ma_len, pull_len, pull_frac, hold_bars):
    ind = indicators(df, ma_len, pull_len, pull_frac, hold_bars)

    close = df["close"]
    low = df["low"]

    trend_up = (close > ind["ma"]) & (ind["ma_slope"] > 0)
    shallow_pullback = (close < ind["pullback_level"]) & (close > ind["low_prev"])

    valid = ind["ma"].notna() & ind["ma_slope"].notna() & ind["pullback_level"].notna() & ind["low_prev"].notna()

    entries = trend_up & shallow_pullback & valid
    entries = entries.fillna(False)

    continuation = close > ind["roll_max"]
    broke_trend = close < ind["ma"]

    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)
    cont_arr = continuation.to_numpy()
    broke_arr = broke_trend.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in entry_idx:
        exit_pos = None
        max_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, max_j + 1):
            if cont_arr[j] or broke_arr[j]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = max_j
        exits_arr[exit_pos] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits