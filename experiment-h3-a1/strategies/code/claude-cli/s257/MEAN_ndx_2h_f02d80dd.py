import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "band_k": (1.0, 4.0, "float"),
    "vol_mult": (1.1, 3.0, "float"),
    "hold_max": (3, 40, "int"),
    "close_pos": (0.15, 0.5, "float"),
}


def indicators(df, ma_n, band_k, vol_mult, hold_max, close_pos):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ma = close.rolling(ma_n).mean()
    ret = close.pct_change()
    ret_std = ret.rolling(ma_n).std()
    lower_band = ma - band_k * ret_std * close

    vol_ma50 = volume.rolling(50).mean()
    vol_ratio_prev = (volume / vol_ma50).shift(1)

    bar_range = (high - low).replace(0, np.nan)
    close_in_range = (close - low) / bar_range
    close_thresh = 1.0 - close_pos

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["lower_band"] = lower_band
    out["ret_std"] = ret_std
    out["vol_ratio_prev"] = vol_ratio_prev
    out["close_in_range"] = close_in_range
    out["close_thresh"] = close_thresh
    return out


def generate_signals(df, ma_n, band_k, vol_mult, hold_max, close_pos):
    close = df["close"]

    ind = indicators(df, ma_n, band_k, vol_mult, hold_max, close_pos)

    below_band = close < ind["lower_band"]
    prev_vol_spike = ind["vol_ratio_prev"] > vol_mult
    upper_third_close = ind["close_in_range"] > ind["close_thresh"]

    entries = (below_band & prev_vol_spike & upper_third_close).fillna(False)

    cross_above_ma = close > ind["ma"]

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    cross_arr = cross_above_ma.fillna(False).to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if cross_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits