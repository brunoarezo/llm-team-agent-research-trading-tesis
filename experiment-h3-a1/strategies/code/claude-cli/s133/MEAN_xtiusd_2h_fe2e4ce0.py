import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "mult_vol": (1.3, 4.0, "float"),
    "atr_n": (10, 40, "int"),
    "k_atr": (0.2, 2.5, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, vol_n, mult_vol, atr_n, k_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio = volume / vol_avg

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    bar_return = close - df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    ma_close = close.rolling(atr_n, min_periods=atr_n).mean()
    lower_band = ma_close - k_atr * atr

    dist_to_band = close - lower_band

    out = pd.DataFrame(index=df.index)
    out["vol_ratio"] = vol_ratio
    out["close_pos_in_range"] = close_pos_in_range
    out["bar_return"] = bar_return
    out["atr"] = atr
    out["ma_close"] = ma_close
    out["lower_band"] = lower_band
    out["dist_to_band"] = dist_to_band
    return out


def generate_signals(df, vol_n, mult_vol, atr_n, k_atr, hold_max):
    ind = indicators(df, vol_n, mult_vol, atr_n, k_atr, hold_max)

    vol_spike = ind["vol_ratio"] > mult_vol
    negative_bar = ind["bar_return"] < 0
    low_close_in_range = ind["close_pos_in_range"] <= 0.25
    below_band = df["close"] < ind["lower_band"]

    setup = vol_spike & negative_bar & low_close_in_range & below_band
    setup = setup.fillna(False)

    entries = setup.shift(1).fillna(False)
    entries = entries & entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    entries_arr = entries.to_numpy()
    close_arr = df["close"].to_numpy()
    ma_arr = ind["ma_close"].to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = (
                not np.isnan(ma_arr[i]) and close_arr[i] >= ma_arr[i]
            )
            if recovered or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                continue

        if entries_arr[i] and not in_position:
            in_position = True
            entry_idx = i

    return entries, exits