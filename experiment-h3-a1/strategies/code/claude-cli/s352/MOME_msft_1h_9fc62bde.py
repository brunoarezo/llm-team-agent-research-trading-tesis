import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_window": (300, 700, "int"),
    "fast_window": (20, 120, "int"),
    "vol_window": (20, 120, "int"),
    "vol_mult": (1.0, 2.5, "float"),
}


def indicators(df, mom_window, fast_window, vol_window, vol_mult):
    close = df["close"]
    volume = df["volume"]

    mom = close - close.shift(mom_window)

    sma_fast = close.rolling(fast_window).mean()
    sma_fast_prev = sma_fast.shift(fast_window)
    sma_slope = sma_fast - sma_fast_prev

    vol_avg = volume.rolling(vol_window).mean()
    vol_ratio = volume / vol_avg

    out = pd.DataFrame(index=df.index)
    out["mom"] = mom
    out["sma_fast"] = sma_fast
    out["sma_slope"] = sma_slope
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["vol_threshold"] = vol_mult
    return out


def generate_signals(df, mom_window, fast_window, vol_window, vol_mult):
    close = df["close"]
    volume = df["volume"]

    mom = close - close.shift(mom_window)

    sma_fast = close.rolling(fast_window).mean()
    sma_fast_prev = sma_fast.shift(fast_window)
    sma_slope_positive = sma_fast > sma_fast_prev

    vol_avg = volume.rolling(vol_window).mean()
    high_participation = volume > (vol_mult * vol_avg)

    above_sma = close > sma_fast
    positive_momentum = mom > 0

    entries = positive_momentum & above_sma & sma_slope_positive & high_participation
    entries = entries.fillna(False)

    below_sma = close < sma_fast
    negative_momentum = mom < 0
    exits = below_sma | negative_momentum
    exits = exits.fillna(False)

    return entries, exits