import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (5, 30, "int"),
    "k_in": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "vol_n": (20, 120, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_media, k_in, atr_n, vol_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(n_media).mean()
    std = close.rolling(n_media).std()
    lower_band = sma - k_in * std

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    vol_ratio = atr / close
    vol_ratio_median = vol_ratio.rolling(vol_n).median()

    out = pd.DataFrame(
        {
            "sma": sma,
            "std": std,
            "lower_band": lower_band,
            "atr": atr,
            "vol_ratio": vol_ratio,
            "vol_ratio_median": vol_ratio_median,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_media, k_in, atr_n, vol_n, hold_max):
    ind = indicators(df, n_media, k_in, atr_n, vol_n, hold_max)
    close = df["close"]

    raw_entry = (close < ind["lower_band"]) & (ind["vol_ratio"] > ind["vol_ratio_median"])
    raw_exit_sma = close > ind["sma"]

    raw_entry = raw_entry.fillna(False)
    raw_exit_sma = raw_exit_sma.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    for i in range(len(df)):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if raw_exit_sma.iloc[i] or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False

    return entries, exits