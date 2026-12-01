import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (8, 60, "int"),
    "atr_len": (10, 40, "int"),
    "entry_z": (0.2, 1.5, "float"),
    "exit_z": (-0.5, 0.5, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, lookback, atr_len, entry_z, exit_z, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    atrn = atr / close

    ret = (close - close.shift(lookback)) / close.shift(lookback)
    denom = atrn * math.sqrt(lookback)
    denom_safe = denom.where(denom > 0, np.nan)

    mom_z = ret / denom_safe

    sma = close.rolling(window=lookback, min_periods=lookback).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["atrn"] = atrn
    out["mom_z"] = mom_z
    out["sma"] = sma
    out["close_above_sma"] = close > sma

    return out


def generate_signals(df, lookback, atr_len, entry_z, exit_z, hold_max):
    ind = indicators(df, lookback, atr_len, entry_z, exit_z, hold_max)

    mom_z = ind["mom_z"]
    close_above_sma = ind["close_above_sma"]
    close_below_sma = ~close_above_sma

    valid = mom_z.notna() & close_above_sma.notna()

    entry_cond = (mom_z > entry_z) & close_above_sma & valid
    exit_cond = ((mom_z < exit_z) | close_below_sma) & mom_z.notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_vals = entry_cond.to_numpy()
    exit_vals = exit_cond.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_vals[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s