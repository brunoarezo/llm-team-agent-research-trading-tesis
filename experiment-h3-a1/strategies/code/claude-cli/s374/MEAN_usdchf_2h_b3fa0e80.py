import pandas as pd
import numpy as np

PARAM_SPACE = {
    "bb_len": (10, 40, "int"),
    "bb_k": (1.5, 3.0, "float"),
    "vol_ratio": (0.4, 1.0, "float"),
    "hold_max": (5, 40, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, bb_len, bb_k, vol_ratio, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ma = close.rolling(bb_len).mean()
    std = close.rolling(bb_len).std()
    lower_band = ma - bb_k * std
    upper_band = ma + bb_k * std

    vol_avg = volume.rolling(bb_len).mean()
    vol_rel = volume / vol_avg

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    low_min_prev = low.shift(1).rolling(bb_len).min()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["lower_band"] = lower_band
    out["upper_band"] = upper_band
    out["vol_avg"] = vol_avg
    out["vol_rel"] = vol_rel
    out["atr"] = atr
    out["low_min_prev"] = low_min_prev
    out["stop_level"] = low_min_prev - stop_atr * atr
    return out


def generate_signals(df, bb_len, bb_k, vol_ratio, hold_max, stop_atr):
    close = df["close"]
    ind = indicators(df, bb_len, bb_k, vol_ratio, hold_max, stop_atr)

    entries = (close < ind["lower_band"]) & (ind["vol_rel"] < vol_ratio)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    ma_vals = ind["ma"].values
    stop_vals = ind["stop_level"].values
    entries_vals = entries.values

    in_position = False
    bars_in_pos = 0
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                bars_in_pos = 0
                stop_level = stop_vals[i]
            continue

        bars_in_pos += 1
        hit_ma = not np.isnan(ma_vals[i]) and close_vals[i] >= ma_vals[i]
        hit_time = bars_in_pos >= hold_max
        hit_stop = not np.isnan(stop_level) and close_vals[i] < stop_level

        if hit_ma or hit_time or hit_stop:
            exits.iloc[i] = True
            in_position = False
            bars_in_pos = 0
            stop_level = np.nan

    return entries, exits