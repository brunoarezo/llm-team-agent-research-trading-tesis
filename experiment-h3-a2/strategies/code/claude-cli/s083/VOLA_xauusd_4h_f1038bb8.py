import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "p_mult": (0.5, 2.5, "float"),
    "tp_mult": (0.5, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, p_mult, tp_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    bar_range = high - low
    body = close - open_

    panic_bar = (body <= -p_mult * atr) & (bar_range >= 1.5 * atr)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["true_range"] = tr
    out["body"] = body
    out["bar_range"] = bar_range
    out["panic_bar"] = panic_bar.astype(float)
    out["panic_low"] = low.where(panic_bar)
    out["panic_atr"] = atr.where(panic_bar)
    return out


def generate_signals(df, atr_n, p_mult, tp_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, atr_n, p_mult, tp_mult, hold_max)
    atr = ind["atr"]
    panic_bar = ind["panic_bar"].astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    panic_prev = panic_bar.shift(1).fillna(False)
    confirm = (close > open_) & (close > close.shift(1))
    entry_signal = (panic_prev & confirm).fillna(False)

    panic_low_prev = low.shift(1)
    atr_prev = atr.shift(1)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    invalidation_level = np.nan
    bars_held = 0

    idx = df.index
    close_vals = close.values
    entry_signal_vals = entry_signal.values
    panic_low_prev_vals = panic_low_prev.values
    atr_prev_vals = atr_prev.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close_vals[i]
            tp_level = entry_price + tp_mult * entry_atr
            hit_tp = c >= tp_level
            hit_invalid = c <= invalidation_level
            hit_time = bars_held >= hold_max

            if hit_tp or hit_invalid or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                invalidation_level = np.nan
                bars_held = 0
        else:
            if entry_signal_vals[i] and not np.isnan(panic_low_prev_vals[i]) and not np.isnan(atr_prev_vals[i]):
                entries_arr[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_prev_vals[i]
                invalidation_level = panic_low_prev_vals[i]
                bars_held = 0

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits