import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "range_mult": (1.0, 4.0, "float"),
    "atr_window": (10, 80, "int"),
    "close_pos": (0.1, 0.5, "float"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, range_mult, atr_window, close_pos, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean().shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr

    denom = bar_range.replace(0, np.nan)
    close_position = (close - low) / denom

    bearish = close < open_

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "range_ratio": range_ratio,
            "close_position": close_position,
            "bearish": bearish.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, range_mult, atr_window, close_pos, hold_bars):
    ind = indicators(df, range_mult, atr_window, close_pos, hold_bars)

    high = df["high"]
    close = df["close"]
    open_ = df["open"]

    range_ratio = ind["range_ratio"]
    close_position = ind["close_position"]
    bearish = close < open_

    valid = range_ratio.notna() & close_position.notna()

    entries = (
        valid
        & (range_ratio >= range_mult)
        & bearish
        & (close_position <= close_pos)
    )
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        entry_high = high.iloc[i]
        time_exit_pos = i + hold_bars
        exit_pos = None
        # look for early exit: close surpasses entry bar's high, strictly after entry bar
        last_pos = min(time_exit_pos, n - 1)
        for j in range(i + 1, last_pos + 1):
            if close.iloc[j] > entry_high:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = last_pos
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits