import pandas as pd
import numpy as np


PARAM_SPACE = {
    "sma_n": (20, 100, "int"),
    "pullback_n": (5, 30, "int"),
    "atr_mult": (0.5, 2.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, sma_n, pullback_n, atr_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(14).mean()

    sma = close.rolling(sma_n).mean()
    ref_lag = max(int(sma_n / 2), 1)
    sma_ref = sma.shift(ref_lag)

    roll_max_close = close.rolling(pullback_n).max()
    pullback_level = roll_max_close - atr_mult * atr

    out = pd.DataFrame(
        {
            "sma": sma,
            "sma_ref": sma_ref,
            "atr": atr,
            "roll_max_close": roll_max_close,
            "pullback_level": pullback_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_n, pullback_n, atr_mult, hold_max):
    ind = indicators(df, sma_n, pullback_n, atr_mult, hold_max)

    trend = (df["close"] > ind["sma"]) & (ind["sma"] > ind["sma_ref"])
    pullback = df["close"] <= ind["pullback_level"]
    raw_entry = (trend & pullback).fillna(False).to_numpy()

    n = len(df)
    close = df["close"].to_numpy(dtype=float)
    sma = ind["sma"].to_numpy(dtype=float)
    roll_max_close = ind["roll_max_close"].to_numpy(dtype=float)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    recovery_level = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                recovery_level = roll_max_close[i]
        else:
            bars_held = i - entry_idx
            cond_recover = (not np.isnan(recovery_level)) and close[i] > recovery_level
            cond_stop = (not np.isnan(sma[i])) and close[i] < sma[i]
            cond_time = bars_held >= hold_max

            if cond_recover or cond_stop or cond_time:
                exits[i] = True
                in_position = False
                entry_idx = -1
                recovery_level = np.nan

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)

    return entries, exits