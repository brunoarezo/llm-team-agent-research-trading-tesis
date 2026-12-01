import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (40, 100, "int"),
    "k": (2.0, 3.0, "float"),
    "vol_mult": (1.5, 2.5, "float"),
    "hold_max": (8, 24, "int"),
}


def indicators(df, ma_len, k, vol_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    sma = close.rolling(ma_len, min_periods=ma_len).mean()
    std = close.rolling(ma_len, min_periods=ma_len).std()
    lower_band = sma - k * std

    vol_avg = volume.rolling(ma_len, min_periods=ma_len).mean()
    vol_ratio = volume / vol_avg

    deviation = (close - sma) / std.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["deviation"] = deviation

    return out


def generate_signals(df, ma_len, k, vol_mult, hold_max):
    ind = indicators(df, ma_len, k, vol_mult, hold_max)
    close = df["close"]

    sma = ind["sma"]
    lower_band = ind["lower_band"]
    vol_ratio = ind["vol_ratio"]

    valid = sma.notna() & lower_band.notna() & vol_ratio.notna()

    entries_raw = valid & (close < lower_band) & (vol_ratio > vol_mult)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_idx = -1

    close_vals = close.values
    sma_vals = sma.values
    entries_raw_vals = entries_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                in_position = True
                bars_held = 0
                entry_idx = i
                entries_arr[i] = True
        else:
            bars_held += 1
            sma_i = sma_vals[i]
            cross_up = (not np.isnan(sma_i)) and (close_vals[i] > sma_i)
            time_out = bars_held >= hold_max
            if cross_up or time_out:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                entry_idx = -1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits