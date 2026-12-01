import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 6, "int"),
    "vol_n": (5, 30, "int"),
    "vol_ratio": (0.5, 1.2, "float"),
    "ma_n": (10, 40, "int"),
    "k_sd": (1.0, 3.0, "float"),
}


def indicators(df, n_down, vol_n, vol_ratio, ma_n, k_sd):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    bearish = (close < open_).astype(int)
    bearish_streak = bearish.groupby((bearish != bearish.shift()).cumsum()).cumsum()
    bearish_streak = bearish_streak.where(bearish == 1, 0)

    vol_avg = volume.rolling(vol_n).mean()
    vol_thresh = vol_avg * vol_ratio

    ma = close.rolling(ma_n).mean()
    sd = close.rolling(ma_n).std()
    lower_band = ma - k_sd * sd

    out = pd.DataFrame(index=df.index)
    out["bearish_streak"] = bearish_streak
    out["volume"] = volume
    out["vol_avg"] = vol_avg
    out["vol_thresh"] = vol_thresh
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["close"] = close
    return out


def generate_signals(df, n_down, vol_n, vol_ratio, ma_n, k_sd):
    ind = indicators(df, n_down, vol_n, vol_ratio, ma_n, k_sd)

    streak_ok = ind["bearish_streak"] >= n_down
    vol_ok = ind["volume"] < ind["vol_thresh"]
    band_ok = ind["close"] < ind["lower_band"]

    raw_entry = streak_ok & vol_ok & band_ok
    entries = raw_entry.shift(1).fillna(False).astype(bool)

    cross_up = (ind["close"] > ind["ma"]) & (ind["close"].shift(1) <= ind["ma"].shift(1))
    exits_signal = cross_up.shift(1).fillna(False).astype(bool)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_pos = 0
    hold_max = ma_n

    for i in range(len(df)):
        if in_position:
            bars_in_pos += 1
            if exits_signal.iloc[i] or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
        elif entries.iloc[i]:
            in_position = True
            bars_in_pos = 0

    return entries, exits