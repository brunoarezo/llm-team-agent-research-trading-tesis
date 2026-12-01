import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (5, 30, "int"),
    "vol_n": (10, 60, "int"),
    "vol_mult": (1.1, 3.0, "float"),
    "exit_mult": (0.3, 1.2, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, don_n, vol_n, vol_mult, exit_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    donchian_high = close.shift(1).rolling(don_n).max()
    vol_avg = volume.shift(1).rolling(vol_n).mean()

    breakout = close > donchian_high
    vol_ratio = volume / vol_avg
    entry_condition = breakout & (vol_ratio > vol_mult)
    exhaustion_condition = vol_ratio < exit_mult

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["breakout"] = breakout
    out["entry_condition"] = entry_condition
    out["exhaustion_condition"] = exhaustion_condition
    return out


def generate_signals(df, don_n, vol_n, vol_mult, exit_mult, hold_max):
    ind = indicators(df, don_n, vol_n, vol_mult, exit_mult, hold_max)

    entry_condition = ind["entry_condition"].fillna(False)
    exhaustion_condition = ind["exhaustion_condition"].fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    entry_vals = entry_condition.to_numpy()
    exhaustion_vals = exhaustion_condition.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exhaustion_vals[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits