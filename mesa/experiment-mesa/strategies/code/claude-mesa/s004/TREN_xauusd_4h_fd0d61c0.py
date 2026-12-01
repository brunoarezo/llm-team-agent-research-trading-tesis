import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_win": (60, 400, "int"),
    "k": (4, 14, "int"),
    "close_frac": (0.45, 0.90, "float"),
    "tgt_mult": (2.0, 10.0, "float"),
}


def indicators(df, trend_win, k, close_frac, tgt_mult):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    sma_trend = close.rolling(window=trend_win, min_periods=trend_win).mean().shift(1)
    min_low_k = low.rolling(window=k, min_periods=k).min().shift(1)

    rng = high - low
    close_pos = (close - low) / rng.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["min_low_k"] = min_low_k
    out["range"] = rng
    out["close_pos"] = close_pos
    return out


def generate_signals(df, trend_win, k, close_frac, tgt_mult):
    close = df["close"]
    low = df["low"]
    high = df["high"]
    idx = df.index

    ind = indicators(df, trend_win, k, close_frac, tgt_mult)
    sma_trend = ind["sma_trend"]
    min_low_k = ind["min_low_k"]

    hour = idx.hour

    valid_hour = hour != 0
    cond_trend = close > sma_trend
    cond_newlow = low <= min_low_k
    cond_range = high > low
    rng = (high - low)
    cond_close_pos = (close - low) >= close_frac * rng

    raw_entry = (
        valid_hour
        & cond_trend
        & cond_newlow
        & cond_range
        & cond_close_pos
        & sma_trend.notna()
        & min_low_k.notna()
    )

    n = len(idx)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    low_vals = low.values
    high_vals = high.values
    hour_vals = hour.values
    raw_entry_vals = raw_entry.values

    in_position = False
    stop_level = 0.0
    risk = 0.0
    entry_bar = -1
    target_price = 0.0

    max_hold = 320

    i = 0
    while i < n:
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                entry_bar = i
                stop_level = low_vals[i]
                risk = close_vals[i] - low_vals[i]
                target_price = close_vals[i] + tgt_mult * risk
            i += 1
        else:
            j = i
            c = close_vals[j]
            cond_stop = c < stop_level
            cond_target = c >= target_price
            cond_time = (j - entry_bar) >= max_hold

            if cond_stop or cond_target or cond_time:
                exit_idx = j
                if hour_vals[exit_idx] == 0 and exit_idx + 1 < n:
                    exit_idx = exit_idx + 1
                if exit_idx < n:
                    exits[exit_idx] = True
                in_position = False
                i = exit_idx + 1
            else:
                i += 1

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s