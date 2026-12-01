import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "vol_mult": (1.2, 3.5, "float"),
    "close_pos": (0.55, 0.9, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, vol_n, vol_mult, close_pos, hold_bars):
    volume = df["volume"]
    avg_vol = volume.rolling(vol_n, min_periods=vol_n).mean().shift(1)
    vol_ratio = volume / avg_vol

    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_position = (df["close"] - df["low"]) / rng

    out = pd.DataFrame(index=df.index)
    out["vol_ratio"] = vol_ratio
    out["close_position"] = close_position
    out["avg_vol"] = avg_vol
    return out


def generate_signals(df, vol_n, vol_mult, close_pos, hold_bars):
    ind = indicators(df, vol_n, vol_mult, close_pos, hold_bars)

    vol_ratio = ind["vol_ratio"]
    close_position = ind["close_position"]

    raw_entry = (vol_ratio > vol_mult) & (close_position >= close_pos)
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0
    signal_low = np.nan

    idx = df.index
    close = df["close"]
    low = df["low"]

    for i in range(len(idx)):
        if in_position:
            bars_since_entry += 1
            if close.iloc[i] < signal_low or bars_since_entry >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
                signal_low = np.nan
            continue

        if raw_entry.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            bars_since_entry = 0
            signal_low = low.iloc[i]

    return entries, exits