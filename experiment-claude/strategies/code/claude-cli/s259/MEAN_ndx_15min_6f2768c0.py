import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "range_mult": (1.0, 3.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, lookback, range_mult, vol_mult, hold_max):
    low = df["low"]
    high = df["high"]
    volume = df["volume"]

    rng = high - low

    # Mínimo/máximo de las 'lookback' barras PREVIAS a la actual (sin incluirla).
    min_prev = low.shift(1).rolling(lookback).min()
    max_prev = high.shift(1).rolling(lookback).max()

    # Medias de rango y volumen de las 'lookback' barras PREVIAS (sin incluir la actual).
    rng_mean = rng.shift(1).rolling(lookback).mean()
    vol_mean = volume.shift(1).rolling(lookback).mean()

    range_ratio = rng / rng_mean
    vol_ratio = volume / vol_mean

    out = pd.DataFrame(
        {
            "min_prev": min_prev,
            "max_prev": max_prev,
            "rng": rng,
            "rng_mean": rng_mean,
            "vol_mean": vol_mean,
            "range_ratio": range_ratio,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, range_mult, vol_mult, hold_max):
    ind = indicators(df, lookback, range_mult, vol_mult, hold_max)

    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    raw_entry = (
        (low < ind["min_prev"])
        & (close > ind["min_prev"])
        & (ind["rng"] > range_mult * ind["rng_mean"])
        & (volume > vol_mult * ind["vol_mean"])
    ).fillna(False)

    n = len(df)
    close_vals = close.values
    max_prev_vals = ind["max_prev"].values
    raw_entry_vals = raw_entry.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target = np.nan

    for i in range(n):
        exited_this_bar = False

        if in_position:
            bars_held = i - entry_idx
            if close_vals[i] > target or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                exited_this_bar = True

        if (not in_position) and (not exited_this_bar) and raw_entry_vals[i]:
            if not np.isnan(max_prev_vals[i]):
                entries[i] = True
                in_position = True
                entry_idx = i
                target = max_prev_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits