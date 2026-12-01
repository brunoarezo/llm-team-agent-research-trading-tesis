import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sma": (10, 60, "int"),
    "k": (1.0, 3.0, "float"),
    "k_stop": (2.5, 5.0, "float"),
    "width_max": (0.002, 0.02, "float"),
}


def indicators(df, n_sma, k, k_stop, width_max):
    close = df["close"]
    sma = close.rolling(n_sma).mean()
    std = close.rolling(n_sma).std()

    lower_band = sma - k * std
    stop_band = sma - k_stop * std
    rel_width = std / close

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["stop_band"] = stop_band
    out["rel_width"] = rel_width
    out["width_max"] = width_max
    return out


def generate_signals(df, n_sma, k, k_stop, width_max):
    close = df["close"]
    sma = close.rolling(n_sma).mean()
    std = close.rolling(n_sma).std()

    lower_band = sma - k * std
    stop_band = sma - k_stop * std
    rel_width = std / close

    close_prev = close.shift(1)

    narrow_regime = rel_width < width_max
    below_band = close < lower_band
    turning_up = close > close_prev

    entries = below_band & narrow_regime & turning_up
    entries = entries.fillna(False)

    above_mean = close > sma
    broke_down = close < stop_band

    exits = above_mean | broke_down
    exits = exits.fillna(False)

    return entries, exits