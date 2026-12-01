import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_mult": (1.5, 3.5, "float"),
    "k_rng": (1.0, 2.5, "float"),
    "close_pos": (0.2, 0.45, "float"),
    "atr_period": (10, 30, "int"),
    "hold_max": (5, 20, "int"),
}


def indicators(df, vol_mult, k_rng, close_pos, atr_period, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = (high - low).replace(0, np.nan)

    vol_avg = volume.rolling(50, min_periods=50).mean()
    vol_ratio = volume / vol_avg

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    rng_ratio = (high - low) / atr.replace(0, np.nan)

    close_rel = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    out["rng_ratio"] = rng_ratio
    out["close_rel"] = close_rel
    out["bar_range"] = high - low
    return out


def generate_signals(df, vol_mult, k_rng, close_pos, atr_period, hold_max):
    ind = indicators(df, vol_mult, k_rng, close_pos, atr_period, hold_max)

    vol_ratio = ind["vol_ratio"]
    rng_ratio = ind["rng_ratio"]
    close_rel = ind["close_rel"]

    valid = vol_ratio.notna() & rng_ratio.notna() & close_rel.notna()

    entry_condition = (
        (vol_ratio > vol_mult)
        & (close_rel < close_pos)
        & (rng_ratio > k_rng)
        & valid
    )

    entries = entry_condition.fillna(False)
    exits = pd.Series(False, index=df.index)

    high = df["high"]
    close = df["close"]

    in_position = False
    entry_high = np.nan
    bars_since_entry = 0

    entries_arr = entries.to_numpy()
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_since_entry += 1
            if close_arr[i] > entry_high or bars_since_entry >= hold_max:
                exits_arr[i] = True
                in_position = False
                entry_high = np.nan
                bars_since_entry = 0

        if not in_position and entries_arr[i]:
            in_position = True
            entry_high = high_arr[i]
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits