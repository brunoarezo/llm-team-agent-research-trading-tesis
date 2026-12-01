import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_lookback": (6, 60, "int"),
    "band_sigma": (0.5, 3.0, "float"),
    "fast_move_bars": (1, 4, "int"),
    "max_hold_bars": (2, 10, "int"),
}


def indicators(df, ma_lookback, band_sigma, fast_move_bars, max_hold_bars):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(ma_lookback).mean()
    ret = close.pct_change()
    ret_std = ret.rolling(ma_lookback).std()

    lower_band = ma - band_sigma * ret_std * close

    fast_move = close.pct_change(fast_move_bars)

    vol_median = volume.rolling(50).median()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ret_std"] = ret_std
    out["lower_band"] = lower_band
    out["fast_move"] = fast_move
    out["vol_median"] = vol_median
    out["volume"] = volume
    out["close"] = close

    return out


def generate_signals(df, ma_lookback, band_sigma, fast_move_bars, max_hold_bars):
    ind = indicators(df, ma_lookback, band_sigma, fast_move_bars, max_hold_bars)

    close = df["close"]

    below_band = close < ind["lower_band"]
    fast_drop = ind["fast_move"] < 0
    high_vol = ind["volume"] > ind["vol_median"]

    valid = ind["ma"].notna() & ind["lower_band"].notna() & ind["vol_median"].notna()

    entries = below_band & fast_drop & high_vol & valid
    entries = entries.fillna(False)

    cross_above_ma = close > ind["ma"]

    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if cross_above_ma.iloc[i] or bars_held >= max_hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        if entries.iloc[i] and not in_position:
            in_position = True
            bars_held = 0

    return entries, exits