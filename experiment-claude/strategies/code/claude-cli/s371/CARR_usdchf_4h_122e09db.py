import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sma": (10, 60, "int"),
    "max_dip": (0.005, 0.04, "float"),
    "take": (0.005, 0.04, "float"),
    "n_slope": (3, 20, "int"),
    "vol_len": (10, 40, "int"),
}


def indicators(df, n_sma, max_dip, take, n_slope, vol_len):
    close = df["close"]

    sma = close.rolling(n_sma).mean()
    sma_shifted = sma.shift(n_slope)
    slope_up = sma > sma_shifted

    lower_band = sma * (1 - max_dip)
    upper_band = sma * (1 + take)

    dip_ratio = (close - sma) / sma

    returns = close.pct_change()
    rolling_vol = returns.rolling(vol_len).std()
    vol_median_250 = rolling_vol.rolling(250, min_periods=vol_len).median()
    vol_stable = rolling_vol < vol_median_250

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["lower_band"] = lower_band
    out["upper_band"] = upper_band
    out["dip_ratio"] = dip_ratio
    out["slope_up"] = slope_up
    out["rolling_vol"] = rolling_vol
    out["vol_median_250"] = vol_median_250
    out["vol_stable"] = vol_stable

    return out


def generate_signals(df, n_sma, max_dip, take, n_slope, vol_len):
    close = df["close"]
    ind = indicators(df, n_sma, max_dip, take, n_slope, vol_len)

    sma = ind["sma"]
    lower_band = ind["lower_band"]
    upper_band = ind["upper_band"]
    slope_up = ind["slope_up"]
    vol_stable = ind["vol_stable"]

    retreat = close < sma
    contained = close > lower_band

    entries = retreat & contained & slope_up & vol_stable
    entries = entries.fillna(False)

    exits = (close > upper_band) | (close < lower_band)
    exits = exits.fillna(False)

    valid = sma.notna() & ind["vol_median_250"].notna()
    entries = entries & valid

    return entries, exits