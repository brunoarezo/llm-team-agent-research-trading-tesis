import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_band": (10, 40, "int"),
    "k_band": (1.5, 3.5, "float"),
    "r_mult": (1.0, 2.5, "float"),
    "atr_stop": (1.5, 4.0, "float"),
    "hold_max": (5, 30, "int"),
}


def indicators(df, n_band, k_band, r_mult, atr_stop, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma = close.rolling(n_band).mean()
    std = close.rolling(n_band).std()
    lower_band = sma - k_band * std

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(n_band).mean()
    atr_prev = atr.shift(1)

    capitulation = tr > (r_mult * atr_prev)

    stop_level = close - atr_stop * atr

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["capitulation"] = capitulation.astype(float)
    out["stop_level"] = stop_level

    return out


def generate_signals(df, n_band, k_band, r_mult, atr_stop, hold_max):
    close = df["close"]
    ind = indicators(df, n_band, k_band, r_mult, atr_stop, hold_max)

    sma = ind["sma"]
    lower_band = ind["lower_band"]
    atr_prev = ind["atr_prev"]
    tr = ind["true_range"]

    raw_entry = (
        (close < lower_band)
        & (tr > r_mult * atr_prev)
        & sma.notna()
        & atr_prev.notna()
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
    atr_vals = ind["atr"].values
    raw_entry_vals = raw_entry.values
    low_vals = df["low"].values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
        else:
            bars_held = i - entry_idx
            stop_price = entry_price - atr_stop * entry_atr

            hit_stop = (
                not np.isnan(low_vals[i]) and low_vals[i] <= stop_price
                if not np.isnan(stop_price)
                else False
            )
            reverted = (
                not np.isnan(sma_vals[i]) and close_vals[i] > sma_vals[i]
            )
            time_up = bars_held >= hold_max

            if hit_stop or reverted or time_up:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan

    return entries, exits