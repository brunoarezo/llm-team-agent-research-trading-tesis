import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "break_n": (10, 60, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "vol_len": (10, 50, "int"),
    "atr_stop": (1.0, 5.0, "float"),
    "hold_max": (20, 150, "int"),
}


def indicators(df, break_n, vol_mult, vol_len, atr_stop, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    highest_prev = high.rolling(window=break_n, min_periods=break_n).max().shift(1)

    vol_ma = volume.rolling(window=vol_len, min_periods=vol_len).mean()
    vol_ratio = volume / vol_ma

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["highest_prev"] = highest_prev
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    return out


def generate_signals(df, break_n, vol_mult, vol_len, atr_stop, hold_max):
    ind = indicators(df, break_n, vol_mult, vol_len, atr_stop, hold_max)

    close = df["close"]
    volume = df["volume"]

    breakout = close > ind["highest_prev"]
    vol_expansion = volume > (vol_mult * ind["vol_ma"])
    ready = ind["highest_prev"].notna() & ind["vol_ma"].notna() & ind["atr"].notna()
    raw_entry = (breakout & vol_expansion & ready).to_numpy()

    close_vals = close.to_numpy()
    atr_vals = ind["atr"].to_numpy()
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    highest_since_entry = -np.inf
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_vals[i] > highest_since_entry:
                highest_since_entry = close_vals[i]

            stop_level = highest_since_entry - atr_stop * atr_vals[i]

            if (close_vals[i] < stop_level) or (bars_held >= hold_max):
                exits.iloc[i] = True
                in_position = False
                highest_since_entry = -np.inf
                bars_held = 0
                continue

        if (not in_position) and raw_entry[i]:
            entries.iloc[i] = True
            in_position = True
            highest_since_entry = close_vals[i]
            bars_held = 0

    return entries, exits