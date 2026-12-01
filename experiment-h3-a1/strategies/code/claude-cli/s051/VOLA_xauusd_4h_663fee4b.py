import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "mult_r": (1.3, 3.5, "float"),
    "stop_atr": (1.0, 4.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, mult_r, stop_atr, hold_max):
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

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_avg = atr.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = high - low
    range_ratio = bar_range / atr_avg

    close_pos = (close - low) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_avg"] = atr_avg
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["bar_high"] = high
    return out


def generate_signals(df, atr_n, mult_r, stop_atr, hold_max):
    ind = indicators(df, atr_n, mult_r, stop_atr, hold_max)
    close = df["close"]

    range_ratio = ind["range_ratio"]
    close_pos = ind["close_pos"]
    atr = ind["atr"]
    bar_high = ind["bar_high"]

    entry_cond = (range_ratio > mult_r) & (close_pos < (1.0 / 3.0))
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan
    entry_bar_high = np.nan

    close_vals = close.to_numpy()
    high_vals = bar_high.to_numpy()
    atr_vals = atr.to_numpy()
    entry_sig = entry_cond.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_sig[i] and not np.isnan(atr_vals[i]):
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                entry_bar_high = high_vals[i]
        else:
            bars_held = i - entry_idx
            stop_price = entry_price - stop_atr * entry_atr

            exit_now = False
            if close_vals[i] > entry_bar_high:
                exit_now = True
            elif close_vals[i] < stop_price:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
                entry_bar_high = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits