import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "or_bars": (2, 8, "int"),
    "dev_mult": (0.3, 2.0, "float"),
    "atr_len": (10, 60, "int"),
    "hold_bars": (4, 16, "int"),
}


def indicators(df, or_bars, dev_mult, atr_len, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    date = df.index.normalize()
    bar_idx = pd.Series(np.arange(len(df)), index=df.index).groupby(date).cumcount() \
        if hasattr(pd.Series, "groupby") else None

    bar_idx = df.groupby(date).cumcount()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    or_low_running = low.where(bar_idx < or_bars)
    or_low = or_low_running.groupby(date).cummin()
    or_low = or_low.where(bar_idx >= or_bars - 1)

    or_high_running = high.where(bar_idx < or_bars)
    or_high = or_high_running.groupby(date).cummax()
    or_high = or_high.where(bar_idx >= or_bars - 1)

    or_low_filled = or_low.groupby(date).ffill()
    or_high_filled = or_high.groupby(date).ffill()

    or_mid = (or_low_filled + or_high_filled) / 2.0

    deviation = (or_low_filled - close) / atr

    out = pd.DataFrame(index=df.index)
    out["bar_idx"] = bar_idx
    out["atr"] = atr
    out["or_low"] = or_low_filled
    out["or_high"] = or_high_filled
    out["or_mid"] = or_mid
    out["deviation"] = deviation
    out["close_above_own_low"] = close > low
    return out


def generate_signals(df, or_bars, dev_mult, atr_len, hold_bars):
    close = df["close"]
    low = df["low"]
    date = df.index.normalize()

    ind = indicators(df, or_bars, dev_mult, atr_len, hold_bars)
    bar_idx = ind["bar_idx"]
    or_mid = ind["or_mid"]
    deviation = ind["deviation"]

    window_bars = or_bars + 8  # ~2 horas de 15min tras el rango de apertura

    in_window = (bar_idx >= or_bars) & (bar_idx < window_bars)
    deviation_ok = deviation > dev_mult
    recovered_own_low = close > low

    raw_entry = in_window & deviation_ok & recovered_own_low & ind["or_mid"].notna()

    # Una sola entrada por día: toma la primera señal válida del día
    already_signaled = raw_entry.groupby(date).cumsum().shift(1).fillna(0) > 0
    entries = raw_entry & (~already_signaled)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    or_mid_arr = or_mid.to_numpy()
    date_arr = date.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if entries_arr[i]:
            entry_day = date_arr[i]
            entry_mid = or_mid_arr[i]
            j = i + 1
            exited = False
            steps = 0
            while j < n and date_arr[j] == entry_day:
                steps += 1
                hit_mid = (not np.isnan(entry_mid)) and (close_arr[j] >= entry_mid)
                hit_time = steps >= hold_bars
                is_last_bar_of_day = (j + 1 >= n) or (date_arr[j + 1] != entry_day)
                if hit_mid or hit_time or is_last_bar_of_day:
                    exits_arr[j] = True
                    exited = True
                    break
                j += 1
            if not exited and j < n:
                exits_arr[j] = True
            i = j + 1
        else:
            i += 1

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits