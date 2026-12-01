import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "p": (0.05, 0.35, "float"),
    "k": (3, 12, "int"),
    "sma_len": (5, 20, "int"),
    "atr_len": (7, 21, "int"),
    "hold_max": (3, 12, "int"),
}


def indicators(df, p, k, sma_len, atr_len, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    rng_safe = rng.replace(0, np.nan)
    close_pos = (close - low) / rng_safe
    close_pos = close_pos.fillna(0.5)

    ret_k = close.pct_change(periods=k)

    sma = close.rolling(window=sma_len, min_periods=sma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    out = pd.DataFrame({
        "close_pos": close_pos,
        "ret_k": ret_k,
        "sma": sma,
        "atr": atr,
    }, index=df.index)

    return out


def generate_signals(df, p, k, sma_len, atr_len, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, p, k, sma_len, atr_len, hold_max)
    close_pos = ind["close_pos"]
    ret_k = ind["ret_k"]
    sma = ind["sma"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = close_pos.notna() & ret_k.notna() & sma.notna() & atr.notna()

    raw_entry = valid & (close_pos < p) & (ret_k < 0) & (close < sma)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_atr = np.nan
    stop_level = np.nan
    bars_held = 0

    close_vals = close.values
    low_vals = low.values
    sma_vals = sma.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_stop = close_vals[i] < stop_level
            hit_sma_exit = (not np.isnan(sma_vals[i])) and (close_vals[i] > sma_vals[i])
            hit_time = bars_held >= hold_max

            if hit_stop or hit_sma_exit or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                entry_atr = np.nan
                stop_level = np.nan
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                entry_low = low_vals[i]
                entry_atr = atr_vals[i]
                stop_level = entry_low - entry_atr
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits