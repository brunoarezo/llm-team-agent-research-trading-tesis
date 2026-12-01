import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (100, 300, "int"),
    "band_n": (10, 40, "int"),
    "band_k": (1.0, 3.0, "float"),
    "vol_mult": (1.0, 2.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, trend_n, band_n, band_k, vol_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    trend_ma = close.rolling(trend_n).mean()

    band_ma = close.rolling(band_n).mean()
    band_std = close.rolling(band_n).std()
    lower_band = band_ma - band_k * band_std

    vol_ma50 = volume.rolling(50).mean()

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["band_ma"] = band_ma
    out["band_std"] = band_std
    out["lower_band"] = lower_band
    out["vol_ma50"] = vol_ma50
    out["vol_ratio"] = volume / vol_ma50
    out["uptrend"] = close > trend_ma
    out["pullback"] = close < lower_band
    out["vol_expansion"] = volume > vol_mult * vol_ma50
    return out


def generate_signals(df, trend_n, band_n, band_k, vol_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    trend_ma = close.rolling(trend_n).mean()
    band_ma = close.rolling(band_n).mean()
    band_std = close.rolling(band_n).std()
    lower_band = band_ma - band_k * band_std
    vol_ma50 = volume.rolling(50).mean()

    uptrend = close > trend_ma
    pullback = close < lower_band
    vol_expansion = volume > vol_mult * vol_ma50

    entries = uptrend & pullback & vol_expansion
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    band_ma_vals = band_ma.values
    close_vals = close.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_in_position += 1
            back_above_band = (
                not np.isnan(band_ma_vals[i]) and close_vals[i] > band_ma_vals[i]
            )
            if back_above_band or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
            continue

        if entries_vals[i]:
            in_position = True
            bars_in_position = 0

    return entries, exits