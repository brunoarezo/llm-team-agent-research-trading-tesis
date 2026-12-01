import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 40, "int"),
    "k": (0.5, 3.5, "float"),
    "atr_n": (5, 25, "int"),
    "r_max": (0.5, 2.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n, k, atr_n, r_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=n, min_periods=n).mean()
    std = close.rolling(window=n, min_periods=n).std()
    lower_band = sma - k * std

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()

    bar_range = high - low
    range_ratio = bar_range / atr

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    return out


def generate_signals(df, n, k, atr_n, r_max, hold_max):
    ind = indicators(df, n, k, atr_n, r_max, hold_max)
    close = df["close"]

    cond_price = close < ind["lower_band"]
    cond_range = ind["bar_range"] < (r_max * ind["atr"])
    raw_entry = (cond_price & cond_range).fillna(False)

    exit_cond = (close >= ind["sma"]).fillna(False)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n_bars):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_cond.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits