import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_atr": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, k_atr, atr_n, hold_max):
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
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = high - low
    bar_return = close - open_
    close_pos_in_range = (close - low) / bar_range.replace(0, np.nan)
    range_atr_ratio = bar_range / atr.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "bar_return": bar_return,
            "close_pos_in_range": close_pos_in_range,
            "range_atr_ratio": range_atr_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_atr, atr_n, hold_max):
    ind = indicators(df, k_atr, atr_n, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    mid_range = low + 0.5 * (high - low)

    entry_cond = (
        (ind["bar_range"] > k_atr * ind["atr"])
        & (ind["bar_return"] < 0)
        & (close > mid_range)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    entry_cond_vals = entry_cond.values

    in_position = False
    entry_high = np.nan
    entry_low = np.nan
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if (
                close_vals[i] > entry_high
                or close_vals[i] < entry_low
                or bars_in_pos >= hold_max
            ):
                exits.iloc[i] = True
                in_position = False
                entry_high = np.nan
                entry_low = np.nan
                bars_in_pos = 0
                continue

        if not in_position and entry_cond_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_high = high_vals[i]
            entry_low = low_vals[i]
            bars_in_pos = 0

    return entries, exits