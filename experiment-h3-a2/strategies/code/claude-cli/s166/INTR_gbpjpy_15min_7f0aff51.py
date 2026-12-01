import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "drop_bars": (2, 12, "int"),
    "atr_mult": (0.8, 3.5, "float"),
    "vol_mult": (0.8, 2.5, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, atr_n, drop_bars, atr_mult, vol_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    close_shift = close.shift(drop_bars)
    displacement = close_shift - close
    displacement_atr = displacement / atr

    vol_avg = volume.rolling(50, min_periods=50).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["close_shift"] = close_shift
    out["displacement"] = displacement
    out["displacement_atr"] = displacement_atr
    out["vol_avg50"] = vol_avg
    out["vol_ratio"] = volume / vol_avg
    return out


def generate_signals(df, atr_n, drop_bars, atr_mult, vol_mult, hold_max):
    close = df["close"]
    ind = indicators(df, atr_n, drop_bars, atr_mult, vol_mult, hold_max)

    displacement_atr = ind["displacement_atr"]
    vol_ratio = ind["vol_ratio"]

    valid = displacement_atr.notna() & vol_ratio.notna()

    raw_entry = valid & (displacement_atr > atr_mult) & (vol_ratio > vol_mult)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    target_price = np.nan

    close_vals = close.values
    close_shift_vals = ind["close_shift"].values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = close_vals[i] >= target_price
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                target_price = np.nan
            continue

        if raw_entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            past_close = close_shift_vals[i]
            target_price = (entry_price + past_close) / 2.0

    return entries, exits