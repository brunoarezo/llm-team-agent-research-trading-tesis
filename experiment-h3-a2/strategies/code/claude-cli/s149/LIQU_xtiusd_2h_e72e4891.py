import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_seq": (2, 6, "int"),
    "n_vol": (10, 40, "int"),
    "k_tics": (1.2, 3.0, "float"),
    "k_band": (0.5, 2.5, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_seq, n_vol, k_tics, k_band, hold_max):
    close = df["close"]
    volume = df["volume"]

    vol_mean = volume.rolling(window=n_vol, min_periods=n_vol).mean()
    vol_ratio = volume / vol_mean

    close_mean = close.rolling(window=n_vol, min_periods=n_vol).mean()
    close_std = close.rolling(window=n_vol, min_periods=n_vol).std()
    lower_band = close_mean - k_band * close_std

    close_down = (close < close.shift(1)).astype(float)
    down_seq_count = close_down.rolling(window=n_seq, min_periods=n_seq).sum()
    seq_down = (down_seq_count >= n_seq).astype(float)

    climax = (vol_ratio > k_tics).astype(float)
    below_band = (close < lower_band).astype(float)

    out = pd.DataFrame(index=df.index)
    out["vol_mean"] = vol_mean
    out["vol_ratio"] = vol_ratio
    out["close_mean"] = close_mean
    out["close_std"] = close_std
    out["lower_band"] = lower_band
    out["seq_down"] = seq_down
    out["climax"] = climax
    out["below_band"] = below_band
    return out


def generate_signals(df, n_seq, n_vol, k_tics, k_band, hold_max):
    close = df["close"]
    high = df["high"]
    volume = df["volume"]

    ind = indicators(df, n_seq, n_vol, k_tics, k_band, hold_max)

    entries = (
        (ind["seq_down"] > 0)
        & (ind["climax"] > 0)
        & (ind["below_band"] > 0)
        & ind["vol_mean"].notna()
        & ind["lower_band"].notna()
    )

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_high = np.nan
    vol_mean_arr = ind["vol_mean"].to_numpy()
    vol_arr = volume.to_numpy()
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    entries_arr = entries.to_numpy()

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            vol_normal = (
                not math.isnan(vol_mean_arr[i]) and vol_arr[i] < vol_mean_arr[i]
            )
            close_above_entry_high = (
                not math.isnan(entry_high) and close_arr[i] > entry_high
            )
            time_stop = bars_in_trade >= hold_max

            if (vol_normal and close_above_entry_high) or time_stop:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_high = np.nan
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0
                entry_high = high_arr[i]

    entries = entries & (~exits)
    return entries, exits