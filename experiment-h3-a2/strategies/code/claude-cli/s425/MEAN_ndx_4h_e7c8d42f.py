import pandas as pd
import numpy as np

PARAM_SPACE = {
    "low_n": (10, 60, "int"),
    "range_mult": (1.2, 3.5, "float"),
    "ma_exit": (5, 40, "int"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, low_n, range_mult, ma_exit, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    close_prev = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - close_prev).abs(),
            (low - close_prev).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=50, min_periods=50).mean()

    rolling_low = low.rolling(window=low_n, min_periods=low_n).min()
    is_lowest = low <= rolling_low

    tr_ratio = tr / atr

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    ma_exit_line = close.rolling(window=ma_exit, min_periods=ma_exit).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["tr_ratio"] = tr_ratio
    out["rolling_low"] = rolling_low
    out["is_lowest"] = is_lowest
    out["close_position"] = close_position
    out["ma_exit_line"] = ma_exit_line

    return out


def generate_signals(df, low_n, range_mult, ma_exit, hold_max):
    ind = indicators(df, low_n, range_mult, ma_exit, hold_max)

    is_lowest = ind["is_lowest"].fillna(False)
    range_outlier = ind["tr_ratio"] > range_mult
    close_upper_third = ind["close_position"] > 0.66

    entries_raw = (is_lowest & range_outlier & close_upper_third).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_bar_high = np.nan
    in_position = False
    bars_since_entry = 0

    close = df["close"]
    high = df["high"]
    ma_exit_line = ind["ma_exit_line"]

    for i in range(len(df)):
        if in_position:
            bars_since_entry += 1
            exit_cond = (
                close.iloc[i] > entry_bar_high
                or (not np.isnan(ma_exit_line.iloc[i]) and close.iloc[i] > ma_exit_line.iloc[i])
                or bars_since_entry >= hold_max
            )
            if exit_cond:
                exits.iloc[i] = True
                in_position = False
                entry_bar_high = np.nan
                bars_since_entry = 0
            continue

        if entries_raw.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            entry_bar_high = high.iloc[i]
            bars_since_entry = 0

    return entries, exits