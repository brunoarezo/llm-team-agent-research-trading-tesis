import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k": (2, 15, "int"),
    "d_in": (1.0, 4.0, "float"),
    "target_frac": (0.2, 0.9, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, atr_n, k, d_in, target_frac, hold_max):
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

    close_shift_k = close.shift(k)
    drop = (close - close_shift_k) / atr

    bar_range = high - low
    capitulation = bar_range > (1.2 * atr)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["drop"] = drop
    out["bar_range"] = bar_range
    out["capitulation"] = capitulation
    return out


def generate_signals(df, atr_n, k, d_in, target_frac, hold_max):
    ind = indicators(df, atr_n, k, d_in, target_frac, hold_max)
    close = df["close"]
    atr = ind["atr"]
    drop = ind["drop"]
    capitulation = ind["capitulation"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry = (drop <= -d_in) & capitulation & atr.notna() & drop.notna()

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    entry_atr = np.nan
    entry_drop_abs = np.nan

    close_vals = close.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_close = close_vals[i]
                entry_atr = atr_vals[i]
                entry_drop_abs = abs(drop.iloc[i])
        else:
            bars_held = i - entry_idx
            target_price = entry_close + target_frac * entry_drop_abs * entry_atr
            stop_price = entry_close - 1.5 * entry_atr

            hit_target = close_vals[i] >= target_price
            hit_stop = close_vals[i] <= stop_price
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_close = np.nan
                entry_atr = np.nan
                entry_drop_abs = np.nan

    return entries, exits