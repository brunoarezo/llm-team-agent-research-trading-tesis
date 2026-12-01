import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (10, 60, "int"),
    "k_atr": (0.5, 3.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_media, k_atr, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ma = close.rolling(n_media).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    threshold = ma - k_atr * atr

    vol_mean = volume.rolling(n_media).mean()

    dislocation = ma - close
    vol_ratio = volume / vol_mean

    out = pd.DataFrame({
        "ma": ma,
        "atr": atr,
        "threshold": threshold,
        "dislocation": dislocation,
        "vol_mean": vol_mean,
        "vol_ratio": vol_ratio,
    }, index=df.index)

    return out


def generate_signals(df, n_media, k_atr, atr_n, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, n_media, k_atr, atr_n, hold_max)

    ma = ind["ma"]
    threshold = ind["threshold"]
    vol_ratio = ind["vol_ratio"]

    below_threshold = close < threshold
    tick_exhaustion = vol_ratio < 1.0
    not_free_fall = close > low

    valid = ma.notna() & threshold.notna() & vol_ratio.notna()

    entries = below_threshold & tick_exhaustion & not_free_fall & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            back_above_ma = bool(close.iloc[i] > ma.iloc[i]) if pd.notna(ma.iloc[i]) else False
            if back_above_ma or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entries.iloc[i]:
                in_position = True
                bars_in_position = 0

    return entries, exits