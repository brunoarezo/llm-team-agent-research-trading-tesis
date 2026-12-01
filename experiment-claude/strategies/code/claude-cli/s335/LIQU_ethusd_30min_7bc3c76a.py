import pandas as pd
import numpy as np

PARAM_SPACE = {
    "band_len": (10, 40, "int"),
    "k_band": (1.5, 3.5, "float"),
    "vol_mult": (1.0, 2.5, "float"),
    "hold_max": (4, 24, "int"),
}


def indicators(df, band_len, k_band, vol_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(band_len).mean()
    std = close.rolling(band_len).std()
    lower_band = sma - k_band * std

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().shift(1)

    bar_range = high - low
    recovery_level = low + bar_range * 0.5

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["atr_prev"] = atr
    out["bar_range"] = bar_range
    out["recovery_level"] = recovery_level
    out["pierced_band"] = low < lower_band
    out["recovered_half"] = close > recovery_level
    out["intense_bar"] = bar_range >= vol_mult * atr
    return out


def generate_signals(df, band_len, k_band, vol_mult, hold_max):
    ind = indicators(df, band_len, k_band, vol_mult, hold_max)
    close = df["close"]
    low = df["low"]

    entry_cond = (
        ind["pierced_band"]
        & ind["recovered_half"]
        & ind["intense_bar"]
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_low = np.nan
    bars_held = 0
    sma_vals = ind["sma"].values
    close_vals = close.values
    low_vals = low.values
    entry_cond_vals = entry_cond.values

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_low = low_vals[i]
                bars_held = 0
        else:
            bars_held += 1
            sma_i = sma_vals[i]
            back_to_mean = (not np.isnan(sma_i)) and close_vals[i] >= sma_i
            invalidated = close_vals[i] < entry_low
            timed_out = bars_held >= hold_max

            if back_to_mean or invalidated or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_low = np.nan
                bars_held = 0

    return entries, exits