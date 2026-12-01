import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 35, "int"),
    "range_mult": (1.0, 3.5, "float"),
    "center_band": (0.05, 0.35, "float"),
    "exit_range_mult": (0.4, 1.3, "float"),
    "hold_max": (4, 20, "int"),
}


def indicators(df, n, range_mult, center_band, exit_range_mult, hold_max):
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

    n_int = int(n)
    atr = tr.shift(1).rolling(window=n_int, min_periods=n_int).mean()

    bar_range = high - low
    bar_range_safe = bar_range.where(bar_range != 0, np.nan)

    range_ratio = bar_range / atr
    close_pos = (close - low) / bar_range_safe
    momentum = close - close.shift(n_int)

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "range_ratio": range_ratio,
            "close_pos": close_pos,
            "momentum": momentum,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, range_mult, center_band, exit_range_mult, hold_max):
    ind = indicators(df, n, range_mult, center_band, exit_range_mult, hold_max)

    atr = ind["atr"]
    bar_range = ind["bar_range"]
    close_pos = ind["close_pos"]
    momentum = ind["momentum"]

    lo_frac = 0.5 - float(center_band)
    hi_frac = 0.5 + float(center_band)

    is_extreme = bar_range > (float(range_mult) * atr)
    is_centered = (close_pos > lo_frac) & (close_pos < hi_frac)
    is_momentum_down = momentum < 0

    raw_entry = (is_extreme & is_centered & is_momentum_down).fillna(False).to_numpy()
    exit_vol_normalized = (bar_range < (float(exit_range_mult) * atr)).fillna(False).to_numpy()

    n_bars = len(df)
    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    hold_max_int = int(hold_max)
    in_position = False
    entry_idx = -1

    for i in range(n_bars):
        if not in_position:
            if raw_entry[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            if exit_vol_normalized[i] or bars_held >= hold_max_int:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries_arr, index=df.index, dtype=bool)
    exits = pd.Series(exits_arr, index=df.index, dtype=bool)
    return entries, exits