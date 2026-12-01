import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (20, 100, "int"),
    "vol_mult": (1.5, 3.5, "float"),
    "close_pos": (0.15, 0.45, "float"),
    "hold_max": (3, 12, "int"),
}


def indicators(df, vol_window, vol_mult, close_pos, hold_max):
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

    atr_norm = tr.rolling(vol_window).mean()
    atr_fast = tr.rolling(3).mean()

    rng = (high - low).replace(0, np.nan)
    close_position = (close - low) / rng

    expansion = tr > (vol_mult * atr_norm)
    low_close = close_position < close_pos

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_norm"] = atr_norm
    out["atr_fast"] = atr_fast
    out["close_position"] = close_position
    out["expansion"] = expansion.astype(float)
    out["low_close"] = low_close.astype(float)
    return out


def generate_signals(df, vol_window, vol_mult, close_pos, hold_max):
    ind = indicators(df, vol_window, vol_mult, close_pos, hold_max)

    expansion_prev = ind["expansion"].shift(1).fillna(0).astype(bool)
    low_close_prev = ind["low_close"].shift(1).fillna(0).astype(bool)

    entries = expansion_prev & low_close_prev
    entries = entries.fillna(False)

    normalized = ind["atr_fast"] < ind["atr_norm"]
    normalized = normalized.fillna(False)

    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entries_arr = entries.values
    normalized_arr = normalized.values
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if normalized_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits