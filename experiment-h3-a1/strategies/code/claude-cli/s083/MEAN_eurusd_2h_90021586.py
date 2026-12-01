import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 80, "int"),
    "band_k": (1.2, 3.0, "float"),
    "slope_n": (5, 25, "int"),
    "flat_k": (0.05, 0.6, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_n, band_k, slope_n, flat_k, hold_max):
    close = df["close"]

    sma = close.rolling(ma_n, min_periods=ma_n).mean()
    std = close.rolling(ma_n, min_periods=ma_n).std()

    sma_lag = sma.shift(slope_n)
    slope_abs = (sma - sma_lag).abs()

    is_flat = slope_abs < (flat_k * std)
    lower_band = sma - band_k * std

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["sma_lag"] = sma_lag
    out["slope_abs"] = slope_abs
    out["is_flat"] = is_flat
    out["lower_band"] = lower_band
    return out


def generate_signals(df, ma_n, band_k, slope_n, flat_k, hold_max):
    close = df["close"]
    ind = indicators(df, ma_n, band_k, slope_n, flat_k, hold_max)

    sma = ind["sma"]
    lower_band = ind["lower_band"]
    is_flat = ind["is_flat"].fillna(False)

    valid = sma.notna() & lower_band.notna()

    raw_entry = (close < lower_band) & is_flat & valid
    raw_exit_signal = (close >= sma) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry.iat[i]:
                entries.iat[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if raw_exit_signal.iat[i] or bars_held >= hold_max:
                exits.iat[i] = True
                in_position = False
                bars_held = 0

    return entries, exits