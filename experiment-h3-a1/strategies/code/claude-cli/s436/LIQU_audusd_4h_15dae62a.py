import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "k": (1.0, 3.0, "float"),
    "hold_max": (4, 30, "int"),
}


def indicators(df, n, k, hold_max):
    close = df["close"]

    sma = close.rolling(window=n, min_periods=n).mean()
    std = close.rolling(window=n, min_periods=n).std()

    lower_band = sma - k * std

    struct_window = n * 3
    rolling_low = close.rolling(window=struct_window, min_periods=struct_window).min()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["rolling_low"] = rolling_low
    return out


def generate_signals(df, n, k, hold_max):
    close = df["close"]
    ind = indicators(df, n, k, hold_max)

    sma = ind["sma"]
    lower_band = ind["lower_band"]
    rolling_low = ind["rolling_low"]

    valid = sma.notna() & lower_band.notna() & rolling_low.notna()

    raw_entry = valid & (close < lower_band) & (close > rolling_low)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    close_vals = close.values
    sma_vals = sma.values
    raw_entry_vals = raw_entry.values

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            reverted = (not np.isnan(sma_vals[i])) and (close_vals[i] >= sma_vals[i])
            timed_out = bars_held >= hold_max
            if reverted or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits