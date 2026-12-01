import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "band_k": (1.0, 4.0, "float"),
    "vol_n": (10, 60, "int"),
    "vol_mult": (0.3, 1.2, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_n, band_k, vol_n, vol_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    std = close.rolling(window=ma_n, min_periods=ma_n).std()
    lower_band = ma - band_k * std

    vol_ma = volume.rolling(window=vol_n, min_periods=vol_n).mean()
    vol_ratio = volume / vol_ma
    vol_threshold = vol_mult * vol_ma

    out = pd.DataFrame(
        {
            "ma": ma,
            "std": std,
            "lower_band": lower_band,
            "vol_ma": vol_ma,
            "vol_ratio": vol_ratio,
            "vol_threshold": vol_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, band_k, vol_n, vol_mult, hold_max):
    ind = indicators(df, ma_n, band_k, vol_n, vol_mult, hold_max)

    close = df["close"]
    volume = df["volume"]

    ma = ind["ma"]
    lower_band = ind["lower_band"]
    vol_threshold = ind["vol_threshold"]

    raw_entry = (close < lower_band) & (volume < vol_threshold)
    raw_entry = raw_entry.fillna(False)

    price_exit = (close >= ma).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    n = len(df)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if price_exit.iloc[i] or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits