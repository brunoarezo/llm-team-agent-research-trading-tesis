import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_mult": (0.5, 3.0, "float"),
    "close_pct": (0.1, 0.5, "float"),
    "hold_bars": (1, 6, "int"),
    "atr_len": (10, 60, "int"),
}

FIX_HOUR = 16  # cierre del fix de Londres a las 16:00


def indicators(df, atr_mult, close_pct, hold_bars, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    rng = high - low
    rng_safe = rng.replace(0.0, np.nan)
    close_pos = (close - low) / rng_safe

    mid = (high + low) / 2.0

    is_fix = pd.Series(df.index.hour == FIX_HOUR, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "range": rng,
            "close_pos": close_pos,
            "mid": mid,
            "is_fix": is_fix,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_mult, close_pct, hold_bars, atr_len):
    ind = indicators(df, atr_mult, close_pct, hold_bars, atr_len)

    n = len(df)
    is_fix_bool = ind["is_fix"] > 0.5
    condition = (
        is_fix_bool
        & (ind["range"] > atr_mult * ind["atr"])
        & (ind["close_pos"] <= close_pct)
    )
    condition = condition.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].to_numpy()
    mid_vals = ind["mid"].to_numpy()
    cond_idx = np.where(condition.to_numpy())[0]

    for i in cond_idx:
        entry_i = i + 1
        if entry_i >= n:
            continue
        if entries.iloc[entry_i]:
            # ya hay una entrada ahi, evitar duplicar la logica de salida
            continue

        entries.iloc[entry_i] = True
        mid_level = mid_vals[i]

        max_j = min(entry_i + hold_bars - 1, n - 1)
        exit_i = max_j
        for j in range(entry_i, max_j + 1):
            if close_vals[j] >= mid_level:
                exit_i = j
                break

        exits.iloc[exit_i] = True

    return entries, exits