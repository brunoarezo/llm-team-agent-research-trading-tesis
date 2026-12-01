import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 50, "int"),
    "k": (1.0, 3.0, "float"),
    "vol_mult": (0.6, 1.4, "float"),
    "vol_n": (10, 50, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_n, k, vol_mult, vol_n, hold_max):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    sd = close.rolling(ma_n, min_periods=ma_n).std()
    lower_band = ma - k * sd

    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio = volume / vol_avg

    deviation = (close - ma) / sd
    close_above_low = close > low

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["deviation"] = deviation
    out["close_above_low"] = close_above_low
    return out


def generate_signals(df, ma_n, k, vol_mult, vol_n, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, ma_n, k, vol_mult, vol_n, hold_max)

    valid = ind["ma"].notna() & ind["sd"].notna() & ind["vol_avg"].notna()

    entry_condition = (
        (close < ind["lower_band"])
        & (ind["vol_ratio"] < vol_mult)
        & (close > low)
        & valid
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    close_vals = close.values
    ma_vals = ind["ma"].values
    entry_vals = entry_condition.values

    for i in range(len(df)):
        if in_position:
            bars_in_position += 1
            if close_vals[i] >= ma_vals[i] or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0

    return entries, exits