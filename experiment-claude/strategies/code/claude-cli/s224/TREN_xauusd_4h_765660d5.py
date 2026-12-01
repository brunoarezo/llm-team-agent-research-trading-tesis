import pandas as pd
import numpy as np

PARAM_SPACE = {
    "media_n": (10, 60, "int"),
    "persist_n": (10, 40, "int"),
    "persist_frac": (0.55, 0.9, "float"),
    "vol_lookback": (20, 80, "int"),
}


def indicators(df, media_n, persist_n, persist_frac, vol_lookback):
    close = df["close"]
    volume = df["volume"]

    media = close.rolling(media_n, min_periods=media_n).mean()

    slope_lag = max(int(media_n / 2), 1)
    media_prev = media.shift(slope_lag)
    slope = media - media_prev

    above = (close > media).astype(float)
    frac_above = above.rolling(persist_n, min_periods=persist_n).mean()

    median_vol = volume.rolling(vol_lookback, min_periods=vol_lookback).median()

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["media_prev"] = media_prev
    out["slope"] = slope
    out["frac_above"] = frac_above
    out["median_vol"] = median_vol
    out["volume"] = volume
    return out


def generate_signals(df, media_n, persist_n, persist_frac, vol_lookback):
    ind = indicators(df, media_n, persist_n, persist_frac, vol_lookback)

    close = df["close"]

    cond_persist_in = ind["frac_above"] >= persist_frac
    cond_slope = ind["slope"] > 0
    cond_participation = ind["volume"] > ind["median_vol"]

    valid = ind["frac_above"].notna() & ind["slope"].notna() & ind["median_vol"].notna()

    entries = cond_persist_in & cond_slope & cond_participation & valid
    entries = entries.fillna(False)

    cond_persist_out = ind["frac_above"] < (1 - persist_frac)
    cond_break_below = close < ind["media"]

    exits = (cond_persist_out | cond_break_below) & ind["frac_above"].notna() & ind["media"].notna()
    exits = exits.fillna(False)

    return entries, exits