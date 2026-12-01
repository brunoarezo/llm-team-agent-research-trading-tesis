import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_long": (100, 300, "int"),
    "sma_short": (10, 40, "int"),
    "band_k": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, sma_long, sma_short, band_k, hold_max):
    close = df["close"]

    sma_long_series = close.rolling(sma_long).mean()
    sma_short_series = close.rolling(sma_short).mean()
    std_short = close.rolling(sma_short).std()
    lower_band = sma_short_series - band_k * std_short

    structure_up = close > sma_long_series
    pullback = close < lower_band

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long_series
    out["sma_short"] = sma_short_series
    out["std_short"] = std_short
    out["lower_band"] = lower_band
    out["structure_up"] = structure_up
    out["pullback"] = pullback

    return out


def generate_signals(df, sma_long, sma_short, band_k, hold_max):
    close = df["close"]

    sma_long_series = close.rolling(sma_long).mean()
    sma_short_series = close.rolling(sma_short).mean()
    std_short = close.rolling(sma_short).std()
    lower_band = sma_short_series - band_k * std_short

    structure_up = close > sma_long_series
    condition = structure_up & (close < lower_band)
    condition_prev = condition.shift(1).fillna(False).astype(bool)

    entries = condition & (~condition_prev)
    entries = entries.fillna(False)

    above_short = close > sma_short_series
    above_short = above_short.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    above_arr = above_short.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if above_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if entries_arr[i] and not in_position:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits