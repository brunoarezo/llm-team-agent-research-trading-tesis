import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_corta": (10, 40, "int"),
    "ma_larga": (100, 300, "int"),
    "vol_n": (10, 40, "int"),
    "k": (1.0, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_corta, ma_larga, vol_n, k, hold_max):
    close = df["close"]

    sma_corta = close.rolling(ma_corta).mean()
    sma_larga = close.rolling(ma_larga).mean()

    returns = close.pct_change()
    vol = returns.rolling(vol_n).std()

    lower_band = sma_corta - k * vol * close

    dist_to_lower = close - lower_band
    dist_to_trend = close - sma_larga

    out = pd.DataFrame(index=df.index)
    out["sma_corta"] = sma_corta
    out["sma_larga"] = sma_larga
    out["vol"] = vol
    out["lower_band"] = lower_band
    out["dist_to_lower"] = dist_to_lower
    out["dist_to_trend"] = dist_to_trend
    return out


def generate_signals(df, ma_corta, ma_larga, vol_n, k, hold_max):
    close = df["close"]
    ind = indicators(df, ma_corta, ma_larga, vol_n, k, hold_max)

    oversold = close < ind["lower_band"]
    trend_ok = close > ind["sma_larga"]

    raw_entry = (oversold & trend_ok).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    close_vals = close.values
    sma_corta_vals = ind["sma_corta"].values
    raw_entry_vals = raw_entry.values

    for i in range(len(df)):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            back_above = (not np.isnan(sma_corta_vals[i])) and close_vals[i] > sma_corta_vals[i]
            timed_out = bars_in_pos >= hold_max
            if back_above or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits