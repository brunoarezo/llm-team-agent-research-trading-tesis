import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (30, 150, "int"),
    "k_band": (1.0, 3.5, "float"),
    "vol_n": (20, 100, "int"),
    "vol_pct": (0.2, 0.6, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_n, k_band, vol_n, vol_pct, hold_max):
    close = df["close"]
    volume = df["volume"]

    sma = close.rolling(ma_n).mean()
    std = close.rolling(ma_n).std()
    lower_band = sma - k_band * std

    vol_threshold = volume.rolling(vol_n).quantile(vol_pct)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["vol_threshold"] = vol_threshold
    out["volume"] = volume
    return out


def generate_signals(df, ma_n, k_band, vol_n, vol_pct, hold_max):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    ind = indicators(df, ma_n, k_band, vol_n, vol_pct, hold_max)
    sma = ind["sma"]
    lower_band = ind["lower_band"]
    vol_threshold = ind["vol_threshold"]

    prev_low = low.shift(1)

    cond_band = close < lower_band
    cond_vol = volume < vol_threshold
    cond_stall = close > prev_low

    entries = cond_band & cond_vol & cond_stall
    entries = entries.fillna(False)

    exit_reversion = close >= sma
    exit_reversion = exit_reversion.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_rev_arr = exit_reversion.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_rev_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits