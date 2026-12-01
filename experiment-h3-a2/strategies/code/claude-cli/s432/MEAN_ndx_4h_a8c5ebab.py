import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "band_len": (10, 60, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "trend_len": (50, 300, "int"),
    "max_hold": (3, 30, "int"),
    "stop_frac": (0.02, 0.10, "float"),
}


def indicators(df, band_len, k_sigma, trend_len, max_hold, stop_frac):
    close = df["close"]

    band_mean = close.rolling(band_len, min_periods=band_len).mean()
    band_std = close.rolling(band_len, min_periods=band_len).std(ddof=0)
    lower_band = band_mean - k_sigma * band_std

    trend_mean = close.rolling(trend_len, min_periods=trend_len).mean()

    dist_to_lower = close - lower_band
    dist_to_trend = close - trend_mean

    out = pd.DataFrame(
        {
            "close": close,
            "band_mean": band_mean,
            "band_std": band_std,
            "lower_band": lower_band,
            "trend_mean": trend_mean,
            "dist_to_lower": dist_to_lower,
            "dist_to_trend": dist_to_trend,
        },
        index=df.index,
    )
    return out


def generate_signals(df, band_len, k_sigma, trend_len, max_hold, stop_frac):
    ind = indicators(df, band_len, k_sigma, trend_len, max_hold, stop_frac)
    close = df["close"]

    raw_entry = (close < ind["lower_band"]) & (close > ind["trend_mean"])
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = None
    bars_held = 0

    close_vals = close.values
    band_mean_vals = ind["band_mean"].values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_held = 0
        else:
            bars_held += 1
            c = close_vals[i]
            bm = band_mean_vals[i]

            reverted = (not math.isnan(bm)) and (c >= bm)
            timed_out = bars_held >= max_hold
            stopped = c < entry_price * (1.0 - stop_frac)

            if reverted or timed_out or stopped:
                exits.iloc[i] = True
                in_position = False
                entry_price = None
                bars_held = 0

    return entries, exits