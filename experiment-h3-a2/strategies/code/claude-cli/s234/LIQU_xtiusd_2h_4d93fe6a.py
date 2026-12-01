import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "j": (3, 8, "int"),
    "ratio_contraccion": (0.4, 1.0, "float"),
    "n": (10, 30, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, j, ratio_contraccion, n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(n, min_periods=n).mean()

    down = (close < prev_close).astype(int)
    reset_group = (down == 0).cumsum()
    down_streak = down.groupby(reset_group).cumsum()

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range
    close_position = close_position.fillna(0.5)

    contraction_ratio = tr / atr

    seq_high = high.rolling(j, min_periods=j).max()

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "down_streak": down_streak,
            "close_position": close_position,
            "contraction_ratio": contraction_ratio,
            "seq_high": seq_high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, j, ratio_contraccion, n, hold_max):
    ind = indicators(df, j, ratio_contraccion, n, hold_max)

    down_streak = ind["down_streak"]
    tr = ind["true_range"]
    atr = ind["atr"]
    close_position = ind["close_position"]
    seq_high = ind["seq_high"]
    close = df["close"]

    raw_entry = (
        (down_streak >= j)
        & (tr < ratio_contraccion * atr)
        & (close_position >= (2.0 / 3.0))
        & atr.notna()
        & seq_high.notna()
    )

    n_bars = len(df)
    raw_entry_vals = raw_entry.to_numpy()
    seq_high_vals = seq_high.to_numpy()
    close_vals = close.to_numpy()

    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    in_position = False
    target = np.nan
    bars_held = 0

    for i in range(n_bars):
        if in_position:
            bars_held += 1
            if close_vals[i] > target or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                target = np.nan
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                target = seq_high_vals[i]
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits