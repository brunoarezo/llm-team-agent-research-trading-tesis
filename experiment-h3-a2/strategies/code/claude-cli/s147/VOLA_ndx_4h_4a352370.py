import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tick_ratio": (0.3, 1.3, "float"),
    "vol_n": (5, 30, "int"),
    "ma_n": (10, 50, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, tick_ratio, vol_n, ma_n, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    volume = df["volume"]

    close_prev1 = close.shift(1)
    open_prev1 = open_.shift(1)
    close_prev2 = close.shift(2)
    open_prev2 = open_.shift(2)
    high_prev1 = high.shift(1)
    high_prev2 = high.shift(2)
    volume_prev1 = volume.shift(1)

    vol_ma = volume.shift(2).rolling(window=vol_n, min_periods=vol_n).mean()
    vol_ratio = volume_prev1 / vol_ma

    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    sma_prev1 = sma.shift(1)

    body1 = close_prev1 - open_prev1
    body2 = close_prev2 - open_prev2
    signal_high = pd.concat([high_prev1, high_prev2], axis=1).max(axis=1)
    dist_to_sma = close_prev1 - sma_prev1

    out = pd.DataFrame(index=df.index)
    out["close_prev1"] = close_prev1
    out["body1"] = body1
    out["body2"] = body2
    out["volume_prev1"] = volume_prev1
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["sma_prev1"] = sma_prev1
    out["dist_to_sma"] = dist_to_sma
    out["signal_high"] = signal_high
    return out


def generate_signals(df, tick_ratio, vol_n, ma_n, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    volume = df["volume"]
    n = len(df)

    close_prev1 = close.shift(1)
    open_prev1 = open_.shift(1)
    close_prev2 = close.shift(2)
    open_prev2 = open_.shift(2)
    high_prev1 = high.shift(1)
    high_prev2 = high.shift(2)
    volume_prev1 = volume.shift(1)

    bearish1 = close_prev1 < open_prev1
    bearish2 = close_prev2 < open_prev2
    two_bearish = bearish1 & bearish2

    vol_ma = volume.shift(2).rolling(window=vol_n, min_periods=vol_n).mean()
    contraction = volume_prev1 < (tick_ratio * vol_ma)

    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    sma_prev1 = sma.shift(1)
    below_sma = close_prev1 < sma_prev1

    raw_entries = (two_bearish & contraction & below_sma).fillna(False)
    signal_high = pd.concat([high_prev1, high_prev2], axis=1).max(axis=1)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    raw_entries_vals = raw_entries.values
    signal_high_vals = signal_high.values

    in_position = False
    bars_held = 0
    exit_level = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_vals[i] > exit_level or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                exit_level = np.nan
                continue

        if (not in_position) and raw_entries_vals[i]:
            level = signal_high_vals[i]
            if not np.isnan(level):
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                exit_level = level

    return entries, exits