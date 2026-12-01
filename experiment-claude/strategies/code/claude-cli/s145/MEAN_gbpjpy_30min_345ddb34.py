import pandas as pd
import numpy as np

PARAM_SPACE = {
    "band_n": (10, 60, "int"),
    "band_k": (1.0, 4.0, "float"),
    "trend_n": (50, 300, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, band_n, band_k, trend_n, hold_max):
    close = df["close"]

    band_mean = close.rolling(band_n).mean()
    band_std = close.rolling(band_n).std()
    lower_band = band_mean - band_k * band_std
    trend_mean = close.rolling(trend_n).mean()

    return pd.DataFrame(
        {
            "band_mean": band_mean,
            "band_std": band_std,
            "lower_band": lower_band,
            "trend_mean": trend_mean,
        },
        index=df.index,
    )


def generate_signals(df, band_n, band_k, trend_n, hold_max):
    ind = indicators(df, band_n, band_k, trend_n, hold_max)
    close = df["close"]

    raw_entry = (close < ind["lower_band"]) & (close > ind["trend_mean"])

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    band_mean_vals = ind["band_mean"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iat[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            bm = band_mean_vals[i]
            recovered = (not np.isnan(bm)) and (close_vals[i] >= bm)
            timed_out = bars_in_position >= hold_max
            if recovered or timed_out:
                exits.iat[i] = True
                in_position = False

    return entries, exits