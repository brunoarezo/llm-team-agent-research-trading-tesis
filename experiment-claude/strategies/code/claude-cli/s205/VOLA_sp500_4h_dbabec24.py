import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rango_mult": (1.2, 3.0, "float"),
    "recup_frac": (0.3, 0.7, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, rango_mult, recup_frac, hold_bars):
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

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr

    close_pos = (close - low) / bar_range.replace(0, np.nan)

    bearish = (close < open_).astype(float)
    range_excess = bar_range - rango_mult * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "range_ratio": range_ratio,
            "close_pos": close_pos,
            "bearish": bearish,
            "range_excess": range_excess,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, rango_mult, recup_frac, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, atr_n, rango_mult, recup_frac, hold_bars)
    atr = ind["atr"]
    bar_range = ind["bar_range"]
    close_pos = ind["close_pos"]

    is_bearish = close < open_
    is_wide_range = bar_range > rango_mult * atr
    is_recovered = close_pos > recup_frac

    entry_signal = (is_bearish & is_wide_range & is_recovered).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    entry_high = np.nan

    entry_arr = entry_signal.to_numpy()
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            target_hit = close_arr[i] > entry_high
            time_up = bars_in_pos >= hold_bars
            if target_hit or time_up:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                entry_high = np.nan
                continue

        if not in_position and entry_arr[i]:
            entries_arr[i] = True
            in_position = True
            bars_in_pos = 0
            entry_high = high_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits