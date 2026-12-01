import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "range_lookback": (4, 20, "int"),
    "compress_mult": (0.3, 1.2, "float"),
    "target_mult": (0.5, 3.0, "float"),
    "stop_mult": (0.3, 1.5, "float"),
}


def indicators(df, range_lookback, compress_mult, target_mult, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Rango previo (R) excluyendo la barra actual: máximo high / mínimo low
    # de las N barras anteriores (shift(1) para no incluir la barra actual).
    prior_high_max = high.shift(1).rolling(window=range_lookback).max()
    prior_low_min = low.shift(1).rolling(window=range_lookback).min()
    R = prior_high_max - prior_low_min

    # ATR(40) clásico, sin filtración de futuro.
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr40 = tr.rolling(window=40).mean()

    compression_threshold = compress_mult * atr40 * math.sqrt(range_lookback)
    is_compressed = R < compression_threshold

    is_breakout = close > prior_high_max

    prior_vol_mean = volume.shift(1).rolling(window=range_lookback).mean()
    participation_ok = volume > prior_vol_mean

    target_level = close + target_mult * R
    stop_level = close - stop_mult * R

    out = pd.DataFrame(index=df.index)
    out["R"] = R
    out["atr40"] = atr40
    out["compression_threshold"] = compression_threshold
    out["prior_high_max"] = prior_high_max
    out["prior_low_min"] = prior_low_min
    out["prior_vol_mean"] = prior_vol_mean
    out["is_compressed"] = is_compressed.astype(float)
    out["is_breakout"] = is_breakout.astype(float)
    out["participation_ok"] = participation_ok.astype(float)
    out["target_level"] = target_level
    out["stop_level"] = stop_level
    return out


def generate_signals(df, range_lookback, compress_mult, target_mult, stop_mult):
    ind = indicators(df, range_lookback, compress_mult, target_mult, stop_mult)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    entry_signal = (
        (ind["is_compressed"] > 0)
        & (ind["is_breakout"] > 0)
        & (ind["participation_ok"] > 0)
        & ind["R"].notna()
        & ind["atr40"].notna()
        & ind["prior_vol_mean"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    target_price = np.nan
    stop_price = np.nan
    broken_level = np.nan

    entry_signal_vals = entry_signal.values
    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    target_level_vals = ind["target_level"].values
    stop_level_vals = ind["stop_level"].values
    prior_high_max_vals = ind["prior_high_max"].values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                target_price = target_level_vals[i]
                stop_price = stop_level_vals[i]
                broken_level = prior_high_max_vals[i]
                entries_arr[i] = True
        else:
            hit_target = high_vals[i] >= target_price
            hit_stop = close_vals[i] <= stop_price
            invalidated = close_vals[i] < broken_level

            if hit_target or hit_stop or invalidated:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                target_price = np.nan
                stop_price = np.nan
                broken_level = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits