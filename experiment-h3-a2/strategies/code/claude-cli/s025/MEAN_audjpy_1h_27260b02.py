import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "sma_period": (10, 40, "int"),
    "k_atr": (1.0, 3.0, "float"),
    "vol_mult": (1.1, 2.5, "float"),
    "max_bars": (4, 24, "int"),
}


def indicators(df, atr_period, sma_period, k_atr, vol_mult, max_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    sma = close.rolling(window=sma_period, min_periods=sma_period).mean()

    lower_band = sma - k_atr * atr

    vol_median = volume.rolling(window=sma_period, min_periods=sma_period).median()
    vol_ratio = volume / vol_median

    bullish_bar = (close > df["open"]).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sma"] = sma
    out["lower_band"] = lower_band
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    out["bullish_bar"] = bullish_bar
    return out


def generate_signals(df, atr_period, sma_period, k_atr, vol_mult, max_bars):
    close = df["close"]
    ind = indicators(df, atr_period, sma_period, k_atr, vol_mult, max_bars)

    sma = ind["sma"]
    atr = ind["atr"]
    lower_band = ind["lower_band"]
    vol_ratio = ind["vol_ratio"]
    bullish_bar = ind["bullish_bar"] > 0

    valid = sma.notna() & atr.notna() & vol_ratio.notna()

    raw_entry = (
        valid
        & (close < lower_band)
        & bullish_bar
        & (vol_ratio > vol_mult)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    close_vals = close.values
    sma_vals = sma.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
        else:
            bars_held = i - entry_idx
            reverted = (not math.isnan(sma_vals[i])) and (close_vals[i] >= sma_vals[i])
            time_stop = bars_held >= max_bars
            emergency = (not math.isnan(entry_atr)) and (
                close_vals[i] < entry_price - 2.0 * entry_atr
            )

            if reverted or time_stop or emergency:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan

    return entries, exits