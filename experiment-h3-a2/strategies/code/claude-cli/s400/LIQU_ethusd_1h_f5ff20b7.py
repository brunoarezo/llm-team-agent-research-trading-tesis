import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "rango_mult": (1.0, 3.5, "float"),
    "atr_len": (10, 100, "int"),
    "ma_len": (8, 60, "int"),
    "hold_max": (4, 30, "int"),
}


def indicators(df, rango_mult, atr_len, ma_len, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    bar_return = close - prev_close

    panic_bar = (tr > rango_mult * atr) & (bar_return < 0)

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["close_pos"] = close_pos
    out["bar_return"] = bar_return
    out["panic_bar"] = panic_bar.astype(float)
    out["ma"] = ma
    return out


def generate_signals(df, rango_mult, atr_len, ma_len, hold_max):
    ind = indicators(df, rango_mult, atr_len, ma_len, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    panic_prev = ind["panic_bar"].shift(1).fillna(0).astype(bool)
    low_prev = low.shift(1)
    close_prev = close.shift(1)

    exhaustion_confirmed = (close > low_prev) & (close > close_prev)

    entries = panic_prev & exhaustion_confirmed
    entries = entries.fillna(False)

    ma = ind["ma"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()

    for i in entry_idx:
        limit = min(i + hold_max, n - 1)
        exit_pos = limit
        for j in range(i + 1, limit + 1):
            ma_j = ma_vals[j]
            if not math.isnan(ma_j) and close_vals[j] >= ma_j:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits