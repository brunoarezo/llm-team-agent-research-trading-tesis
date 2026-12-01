import pandas as pd
import numpy as np

PARAM_SPACE = {
    "band_n": (10, 40, "int"),
    "k": (1.0, 3.0, "float"),
    "trend_n": (100, 300, "int"),
    "max_hold": (3, 20, "int"),
}


def indicators(df, band_n, k, trend_n, max_hold):
    close = df["close"]

    band_sma = close.rolling(band_n).mean()
    band_std = close.rolling(band_n).std()
    lower_band = band_sma - k * band_std

    trend_sma = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["band_sma"] = band_sma
    out["band_std"] = band_std
    out["lower_band"] = lower_band
    out["trend_sma"] = trend_sma
    out["capitulation_gap"] = close - lower_band
    out["trend_gap"] = close - trend_sma
    return out


def generate_signals(df, band_n, k, trend_n, max_hold):
    close = df["close"]

    ind = indicators(df, band_n, k, trend_n, max_hold)

    capitulation = close < ind["lower_band"]
    structure_intact = close > ind["trend_sma"]

    entries = capitulation & structure_intact
    entries = entries.fillna(False)

    back_above_band = close > ind["band_sma"]

    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    back_above_arr = back_above_band.fillna(False).to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            if back_above_arr[i] or bars_in_trade >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits