import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (8, 40, "int"),
    "drop_n": (2, 12, "int"),
    "drop_mult": (1.0, 4.0, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, atr_n, drop_n, drop_mult, hold_max):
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

    cum_ret = close - close.shift(drop_n)

    bar_range = (high - low).replace(0, np.nan)
    absorption = (close - low) / bar_range

    is_weekend = df.index.dayofweek.isin([5, 6])
    is_monday = df.index.dayofweek == 0

    drop_threshold = -drop_mult * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["cum_ret"] = cum_ret
    out["absorption"] = absorption
    out["drop_threshold"] = drop_threshold
    out["is_weekend"] = is_weekend.astype(float)
    out["is_monday"] = is_monday.astype(float)
    return out


def generate_signals(df, atr_n, drop_n, drop_mult, hold_max):
    ind = indicators(df, atr_n, drop_n, drop_mult, hold_max)

    atr = ind["atr"]
    cum_ret = ind["cum_ret"]
    absorption = ind["absorption"]
    drop_threshold = ind["drop_threshold"]
    is_weekend = ind["is_weekend"] > 0.5
    is_monday = ind["is_monday"] > 0.5

    valid = atr.notna() & cum_ret.notna() & absorption.notna()

    entries = (
        is_weekend
        & valid
        & (cum_ret < drop_threshold)
        & (absorption > 0.5)
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"]

    entry_idx = np.flatnonzero(entries.to_numpy())
    monday_arr = is_monday.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    recovery_target = drop_mult / 2.0

    for i in entry_idx:
        entry_price = close_arr[i]
        entry_atr = atr_arr[i]
        if not np.isfinite(entry_atr):
            continue
        recovery_level = entry_price + recovery_target * entry_atr
        limit = min(i + hold_max, n - 1)

        exit_i = None
        for j in range(i + 1, limit + 1):
            if monday_arr[j]:
                exit_i = j
                break
            if close_arr[j] >= recovery_level:
                exit_i = j
                break
        if exit_i is None:
            exit_i = limit

        exits.iloc[exit_i] = True

    return entries, exits