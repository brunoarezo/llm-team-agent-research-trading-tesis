import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (20, 120, "int"),
    "atr_len": (7, 30, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_len, atr_len, z_entry, z_exit, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    z = (close - ma) / atr.replace(0, np.nan)

    atr_norm = atr / close.replace(0, np.nan)
    atr_pct_rank = atr_norm.rolling(500, min_periods=50).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["z"] = z
    out["atr_norm"] = atr_norm
    out["atr_pct_rank"] = atr_pct_rank
    return out


def generate_signals(df, ma_len, atr_len, z_entry, z_exit, hold_max):
    ind = indicators(df, ma_len, atr_len, z_entry, z_exit, hold_max)
    z = ind["z"]
    atr_pct_rank = ind["atr_pct_rank"]

    valid = z.notna() & atr_pct_rank.notna()

    entry_cond = (z < -z_entry) & (atr_pct_rank < 0.70) & valid
    exit_cond = (z >= -z_exit) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entry_arr = entry_cond.to_numpy()
    exit_arr = exit_cond.to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits