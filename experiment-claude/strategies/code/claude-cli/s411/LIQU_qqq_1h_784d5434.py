import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.002, 0.015, "float"),
    "pos_cierre_min": (0.5, 0.85, "float"),
    "rango_mult": (0.8, 2.0, "float"),
    "hold_bars": (2, 8, "int"),
}


def _first_bar_of_day(df):
    day = df.index.normalize() if hasattr(df.index, "normalize") else pd.Series(df.index).dt.normalize()
    day = pd.Series(day, index=df.index)
    is_first = day.ne(day.shift(1))
    is_first.iloc[0] = True
    return day, is_first


def indicators(df, gap_min, pos_cierre_min, rango_mult, hold_bars):
    day, is_first = _first_bar_of_day(df)

    prev_day_close = df["close"].where(is_first).shift(1).ffill()
    gap = df["open"] / prev_day_close - 1.0

    bar_range = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / bar_range.replace(0.0, np.nan)

    first_bar_range = bar_range.where(is_first)
    first_bar_range_only = first_bar_range.dropna()
    median_range_60 = first_bar_range_only.rolling(60, min_periods=20).median()
    median_range_60_full = median_range_60.reindex(df.index).ffill().shift(0)
    median_range_60_full = median_range_60_full.reindex(df.index)
    median_range_60_full = median_range_60_full.ffill()

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first
    out["gap"] = gap
    out["close_pos"] = close_pos
    out["bar_range"] = bar_range
    out["median_first_range_60"] = median_range_60_full
    out["prev_day_close"] = prev_day_close
    out["range_ratio"] = bar_range / median_range_60_full.replace(0.0, np.nan)
    return out


def generate_signals(df, gap_min, pos_cierre_min, rango_mult, hold_bars):
    ind = indicators(df, gap_min, pos_cierre_min, rango_mult, hold_bars)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_first = ind["is_first_bar"]
    gap = ind["gap"]
    close_pos = ind["close_pos"]
    range_ratio = ind["range_ratio"]
    prev_day_close = ind["prev_day_close"]

    cond_gap = gap <= -gap_min
    cond_pos = close_pos >= pos_cierre_min
    cond_range = range_ratio >= rango_mult

    entry_signal = is_first & cond_gap & cond_pos & cond_range & gap.notna() & close_pos.notna() & range_ratio.notna()

    entries = entry_signal.copy()

    n = len(df)
    in_position = False
    entry_idx = -1

    close = df["close"].values
    entry_arr = entries.values
    exit_arr = np.zeros(n, dtype=bool)
    prev_close_arr = prev_day_close.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            gap_closed = close[i] >= prev_close_arr[entry_idx]
            if bars_held >= hold_bars or gap_closed:
                exit_arr[i] = True
                in_position = False

        if not in_position and entry_arr[i]:
            in_position = True
            entry_idx = i
            if exit_arr[i]:
                exit_arr[i] = False

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits