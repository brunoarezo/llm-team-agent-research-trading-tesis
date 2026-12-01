import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "vol_mult": (1.2, 3.0, "float"),
    "bb_n": (10, 40, "int"),
    "bb_k": (1.5, 3.0, "float"),
    "hold_max": (4, 30, "int"),
}


def indicators(df, atr_n, vol_mult, bb_n, bb_k, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bb_mid = close.rolling(bb_n, min_periods=bb_n).mean()
    bb_std = close.rolling(bb_n, min_periods=bb_n).std(ddof=0)
    bb_lower = bb_mid - bb_k * bb_std

    range_expansion = tr >= vol_mult * atr
    bearish_bar = close < open_
    below_band = close < bb_lower

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["bb_mid"] = bb_mid
    out["bb_std"] = bb_std
    out["bb_lower"] = bb_lower
    out["range_expansion"] = range_expansion
    out["bearish_bar"] = bearish_bar
    out["below_band"] = below_band
    return out


def generate_signals(df, atr_n, vol_mult, bb_n, bb_k, hold_max):
    ind = indicators(df, atr_n, vol_mult, bb_n, bb_k, hold_max)

    raw_entry = (
        ind["range_expansion"]
        & ind["bearish_bar"]
        & ind["below_band"]
    ).fillna(False)

    close = df["close"]
    bb_mid = ind["bb_mid"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            mid_val = bb_mid.iloc[i]
            back_above_mid = (not pd.isna(mid_val)) and (close.iloc[i] > mid_val)
            timed_out = bars_held >= hold_max
            if back_above_mid or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits