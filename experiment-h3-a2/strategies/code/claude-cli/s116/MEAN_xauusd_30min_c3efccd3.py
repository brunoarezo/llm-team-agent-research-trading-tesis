import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "k": (1.0, 4.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_n, k, vol_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ma = close.rolling(ma_n).mean()
    ret = close.pct_change()
    std_ret = ret.rolling(ma_n).std()
    band_width = std_ret * close
    lower_band = ma - k * band_width

    rng = (high - low).replace(0, np.nan)
    close_position = (close - low) / rng

    vol_ma = volume.rolling(ma_n).mean()
    vol_ratio = volume / vol_ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["lower_band"] = lower_band
    out["close_position"] = close_position
    out["vol_ratio"] = vol_ratio
    out["dist_to_lower_band"] = close - lower_band
    return out


def generate_signals(df, ma_n, k, vol_mult, hold_max):
    ind = indicators(df, ma_n, k, vol_mult, hold_max)

    close = df["close"]

    below_band = close < ind["lower_band"]
    no_recovery_wick = ind["close_position"] < 0.25
    vol_spike = ind["vol_ratio"] > vol_mult

    entries = (below_band & no_recovery_wick & vol_spike).fillna(False)

    back_above_ma = (close > ind["ma"]).fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    back_above_ma_arr = back_above_ma.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            if back_above_ma_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits