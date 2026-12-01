import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "k_entry": (0.5, 3.0, "float"),
    "k_exit": (0.5, 3.0, "float"),
    "range_pos": (0.15, 0.45, "float"),
    "hold_bars": (1, 4, "int"),
}


def indicators(df, vol_n, k_entry, k_exit, range_pos, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close / close.shift(1) - 1
    sd = ret.rolling(window=vol_n, min_periods=vol_n).std()

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    vol_avg = volume.rolling(window=vol_n, min_periods=vol_n).mean()
    vol_ratio = volume / vol_avg

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sd"] = sd
    out["close_pos"] = close_pos
    out["vol_ratio"] = vol_ratio
    out["drop_threshold"] = -k_entry * sd
    out["recover_threshold"] = k_exit * sd
    return out


def generate_signals(df, vol_n, k_entry, k_exit, range_pos, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close / close.shift(1) - 1
    sd = ret.rolling(window=vol_n, min_periods=vol_n).std()

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    vol_avg = volume.rolling(window=vol_n, min_periods=vol_n).mean()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_condition = (
        (ret <= -k_entry * sd)
        & (close_pos < range_pos)
        & (volume > vol_avg)
        & sd.notna()
        & vol_avg.notna()
        & rng.notna()
    )

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if entry_condition.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close.iloc[i]
        else:
            bars_held = i - entry_idx
            recovered = False
            if not math.isnan(entry_price) and not math.isnan(sd.iloc[i]) and entry_price != 0:
                recovered = (close.iloc[i] / entry_price - 1) >= k_exit * sd.iloc[i]

            if bars_held >= hold_bars or recovered:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    return entries, exits