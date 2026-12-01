import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_win": (5, 20, "int"),
    "slow_win": (40, 150, "int"),
    "ratio_entry": (1.1, 2.0, "float"),
    "floor_atr": (0.0, 1.5, "float"),
    "hold_max": (3, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, fast_win, slow_win, ratio_entry, floor_atr, hold_max):
    tr = _true_range(df)

    rv_corto = tr.rolling(fast_win).mean().shift(1)
    rv_largo = tr.rolling(slow_win).mean().shift(1)

    ratio = rv_corto / rv_largo.replace(0.0, np.nan)

    fast_low = df["low"].rolling(fast_win).min().shift(1)
    floor_level = fast_low + floor_atr * rv_corto

    close_prev = df["close"].shift(1)

    out = pd.DataFrame(
        {
            "tr": tr,
            "rv_corto": rv_corto,
            "rv_largo": rv_largo,
            "ratio": ratio,
            "fast_low": fast_low,
            "floor_level": floor_level,
            "close_prev": close_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fast_win, slow_win, ratio_entry, floor_atr, hold_max):
    ind = indicators(df, fast_win, slow_win, ratio_entry, floor_atr, hold_max)

    ratio = ind["ratio"]
    close_prev = ind["close_prev"]
    floor_level = ind["floor_level"]

    expanded = ratio > ratio_entry
    above_floor = close_prev > floor_level

    entries = (expanded & above_floor).fillna(False)

    normalized = ratio < 1.0
    exit_normal = normalized.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_normal_arr = exit_normal.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if exit_normal_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
            continue

        if entries_arr[i]:
            in_position = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits