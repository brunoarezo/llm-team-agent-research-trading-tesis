import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_max": (0.10, 0.40, "float"),
    "ratio_vol": (0.40, 1.00, "float"),
    "vol_n": (5, 30, "int"),
    "ma_n": (10, 100, "int"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, pos_max, ratio_vol, vol_n, ma_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low
    pos = pd.Series(np.nan, index=df.index)
    valid_rng = rng > 0
    pos[valid_rng] = (close[valid_rng] - low[valid_rng]) / rng[valid_rng]

    vol_ma = volume.rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio = volume / vol_ma

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(
        {
            "pos": pos,
            "vol_ma": vol_ma,
            "vol_ratio": vol_ratio,
            "ma": ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, pos_max, ratio_vol, vol_n, ma_n, hold_max):
    ind = indicators(df, pos_max, ratio_vol, vol_n, ma_n, hold_max)

    pos = ind["pos"]
    pos_prev = pos.shift(1)
    vol_ratio = ind["vol_ratio"]
    ma = ind["ma"]
    close = df["close"]

    cond_pos = (pos < pos_max) & (pos_prev < pos_max)
    cond_vol = vol_ratio < ratio_vol
    cond_ma = close < ma

    raw_entry = (
        cond_pos.fillna(False)
        & cond_vol.fillna(False)
        & cond_ma.fillna(False)
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_vals = raw_entry.to_numpy()
    pos_vals = pos.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False
            p = pos_vals[i]
            if not np.isnan(p) and p > 0.5:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            if exit_now:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits