import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (20, 80, "int"),
    "z_in": (1.2, 3.0, "float"),
    "z_out": (-0.5, 1.0, "float"),
    "max_bars": (8, 48, "int"),
    "vol_mult": (1.0, 2.5, "float"),
}


def indicators(df, n, z_in, z_out, max_bars, vol_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma = close.rolling(n, min_periods=n).mean()
    std = close.rolling(n, min_periods=n).std()
    z = (close - sma) / std.replace(0, np.nan)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    vol_ma = volume.rolling(n, min_periods=n).mean()
    vol_ratio = volume / vol_ma.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["z"] = z
    out["close_pos"] = close_pos
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, n, z_in, z_out, max_bars, vol_mult):
    ind = indicators(df, n, z_in, z_out, max_bars, vol_mult)
    z = ind["z"]
    close_pos = ind["close_pos"]
    vol_ratio = ind["vol_ratio"]

    z_prev = z.shift(1)

    crossed_below = (z_prev >= -z_in) & (z < -z_in)
    upper_half = close_pos > 0.5
    vol_confirm = vol_ratio > vol_mult

    raw_entry = crossed_below & upper_half & vol_confirm
    raw_entry = raw_entry.fillna(False)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    z_vals = z.values
    entry_vals = raw_entry.values

    for i in range(n_bars):
        if in_position:
            bars_in_pos += 1
            zi = z_vals[i]
            reverted = (not np.isnan(zi)) and (zi >= z_out)
            timed_out = bars_in_pos >= max_bars
            if reverted or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0

    return entries, exits