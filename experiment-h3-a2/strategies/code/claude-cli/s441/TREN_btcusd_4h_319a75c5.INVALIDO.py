import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_lookback": (15, 70, "int"),
    "exit_lookback": (6, 30, "int"),
    "vol_fast": (5, 40, "int"),
    "vol_slow": (50, 200, "int"),
}


def indicators(df, entry_lookback, exit_lookback, vol_fast, vol_slow):
    close = df["close"]
    volume = df["volume"]

    entry_channel_max = close.rolling(entry_lookback).max()
    exit_channel_min = close.rolling(exit_lookback).min()

    vol_fast_ma = volume.rolling(vol_fast).mean()
    vol_slow_ma = volume.rolling(vol_slow).mean()
    vol_expansion = vol_fast_ma - vol_slow_ma

    out = pd.DataFrame(
        {
            "entry_channel_max": entry_channel_max,
            "exit_channel_min": exit_channel_min,
            "vol_fast_ma": vol_fast_ma,
            "vol_slow_ma": vol_slow_ma,
            "vol_expansion": vol_expansion,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_lookback, exit_lookback, vol_fast, vol_slow):
    close = df["close"]
    volume = df["volume"]

    entry_channel_max = close.rolling(entry_lookback).max()
    exit_channel_min = close.rolling(exit_lookback).min()

    vol_fast_ma = volume.rolling(vol_fast).mean()
    vol_slow_ma = volume.rolling(vol_slow).mean()

    participation_expanding = vol_fast_ma > vol_slow_ma
    participation_contracting = vol_fast_ma < vol_slow_ma

    at_new_high = close >= entry_channel_max

    entries = at_new_high & participation_expanding

    broke_low_channel = close < exit_channel_min
    exits = broke_low_channel | participation_contracting

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits