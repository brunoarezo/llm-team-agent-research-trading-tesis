import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_win": (10, 60, "int"),
    "k": (1.0, 4.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, ma_win, k, hold_max):
    ma = df["close"].rolling(ma_win).mean()
    sd = df["close"].rolling(ma_win).std()
    lower_band = ma - k * sd
    midpoint = (df["high"] + df["low"]) / 2.0

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["midpoint"] = midpoint
    out["reabsorption"] = (df["low"] < lower_band) & (df["close"] > lower_band)
    out["close_above_mid"] = df["close"] > midpoint
    return out


def generate_signals(df, ma_win, k, hold_max):
    ind = indicators(df, ma_win, k, hold_max)

    raw_signal = ind["reabsorption"] & ind["close_above_mid"]
    entries = raw_signal.shift(1).fillna(False).astype(bool)

    ma = ind["ma"]
    close_ge_ma = df["close"] >= ma

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if bool(close_ge_ma.iloc[i]) or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

        if entries.iloc[i] and not in_position:
            in_position = True
            bars_in_position = 0

    return entries, exits