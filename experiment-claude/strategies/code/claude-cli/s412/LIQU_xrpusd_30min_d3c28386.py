import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_sigma": (1.0, 4.0, "float"),
    "sig_win": (10, 120, "int"),
    "vol_mult": (1.1, 3.5, "float"),
    "hold_max": (1, 20, "int"),
    "stop_sigma": (1.0, 5.0, "float"),
}


def indicators(df, k_sigma, sig_win, vol_mult, hold_max, stop_sigma):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close / close.shift(1) - 1.0
    sigma = ret.rolling(window=sig_win, min_periods=sig_win).std()

    vol_avg = volume.rolling(window=sig_win, min_periods=sig_win).mean()

    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng

    drop_threshold = -k_sigma * sigma

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = volume / vol_avg
    out["close_pos"] = close_pos
    out["drop_threshold"] = drop_threshold
    out["range_mid"] = (high + low) / 2.0
    return out


def generate_signals(df, k_sigma, sig_win, vol_mult, hold_max, stop_sigma):
    ind = indicators(df, k_sigma, sig_win, vol_mult, hold_max, stop_sigma)
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_crash = (
        (ind["ret"] < ind["drop_threshold"])
        & (ind["vol_ratio"] > vol_mult)
        & (ind["close_pos"] < 0.35)
    ).fillna(False)

    in_position = False
    entry_idx = -1
    entry_price = 0.0
    signal_sigma = 0.0
    signal_range_mid = 0.0

    for i in range(n):
        if not in_position:
            if i > 0 and is_crash.iloc[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close.iloc[i]
                signal_sigma = ind["sigma"].iloc[i - 1]
                signal_range_mid = ind["range_mid"].iloc[i - 1]
        else:
            bars_held = i - entry_idx
            recovered = close.iloc[i] >= signal_range_mid
            timed_out = bars_held >= hold_max
            tail_cut = False
            if not np.isnan(signal_sigma):
                tail_cut = close.iloc[i] <= entry_price - stop_sigma * signal_sigma * entry_price

            if recovered or timed_out or tail_cut:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits