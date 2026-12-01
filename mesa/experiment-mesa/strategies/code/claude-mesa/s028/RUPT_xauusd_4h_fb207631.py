import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "s": (20.0, 60.0, "float"),
    "w": (5, 20, "int"),
    "b": (0.02, 0.5, "float"),
    "h": (2, 6, "int"),
}


def indicators(df, s, w, b, h):
    close = df["close"]
    high = df["high"]

    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - close.shift(1)).abs(),
            (df["low"] - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(50, min_periods=50).mean()

    prev_close = close.shift(1)
    grid_floor = s * np.floor(prev_close / s)
    F = grid_floor + s

    contained = close.shift(1) < F
    for i in range(2, w + 1):
        contained = contained & (close.shift(i) < F)

    prev_high_below = high.shift(1) < F

    conquest_threshold = F + b * atr
    conquest_margin = close - conquest_threshold

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["F"] = F
    out["conquest_threshold"] = conquest_threshold
    out["conquest_margin"] = conquest_margin
    out["contained"] = contained.astype(float)
    out["prev_high_below"] = prev_high_below.astype(float)

    return out


def generate_signals(df, s, w, b, h):
    close = df["close"]
    high = df["high"]
    index = df.index

    ind = indicators(df, s, w, b, h)
    F = ind["F"]
    atr = ind["atr"]

    not_midnight = pd.Series(index.hour != 0, index=index)

    conquest = close > (F + b * atr)

    contained = pd.Series(True, index=index)
    for i in range(1, w + 1):
        contained = contained & (close.shift(i) < F)

    prev_high_below = high.shift(1) < F

    valid = atr.notna() & F.notna()

    entries = (
        conquest
        & contained
        & prev_high_below
        & not_midnight
        & valid
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=index)

    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        entry_F = F.iloc[pos]
        exit_pos = None

        for step in range(1, h + 1):
            cur = pos + step
            if cur >= n:
                break
            if close.iloc[cur] < entry_F:
                exit_pos = cur
                break

        if exit_pos is None:
            exit_pos = pos + h
            if exit_pos >= n:
                exit_pos = n - 1

        while index[exit_pos].hour == 0 and exit_pos < n - 1:
            exit_pos += 1

        exits.iloc[exit_pos] = True

    return entries, exits