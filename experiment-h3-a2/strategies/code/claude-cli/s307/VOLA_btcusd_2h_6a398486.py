import pandas as pd
import numpy as np

PARAM_SPACE = {
    "bb_n": (10, 40, "int"),
    "k": (1.0, 3.0, "float"),
    "tick_pct": (60.0, 95.0, "float"),
    "vol_lookback": (100, 300, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, bb_n, k, tick_pct, vol_lookback, hold_max):
    close = df["close"]
    volume = df["volume"]

    sma = close.rolling(bb_n, min_periods=bb_n).mean()
    std = close.rolling(bb_n, min_periods=bb_n).std()
    lower_band = sma - k * std

    vol_prev = volume.shift(1)
    vol_threshold = volume.shift(1).rolling(vol_lookback, min_periods=vol_lookback).quantile(
        tick_pct / 100.0
    )

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["volume_prev"] = vol_prev
    out["volume_threshold"] = vol_threshold
    out["close_below_band"] = close < lower_band
    out["tick_exhaustion"] = (volume < vol_prev) & (vol_prev > vol_threshold)
    out["rebound_in_bar"] = close > df["low"]
    return out


def generate_signals(df, bb_n, k, tick_pct, vol_lookback, hold_max):
    ind = indicators(df, bb_n, k, tick_pct, vol_lookback, hold_max)
    close = df["close"]

    entries = (
        ind["close_below_band"]
        & ind["tick_exhaustion"]
        & ind["rebound_in_bar"]
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered_sma = (
                not pd.isna(ind["sma"].iloc[i]) and close.iloc[i] >= ind["sma"].iloc[i]
            )
            if recovered_sma or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False

        if not in_position and entries.iloc[i]:
            in_position = True
            entry_idx = i

    return entries, exits