import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_k": (0.3, 2.5, "float"),
    "atr_n": (5, 40, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "ma_n": (5, 40, "int"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, drop_k, atr_n, vol_mult, ma_n, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    vol_avg = volume.rolling(atr_n).mean()

    bar1_down = close.shift(1) < open_.shift(1)
    bar2_down = close < open_

    two_bar_drop = close.shift(2) - close
    drop_threshold = drop_k * atr

    vol_ratio = volume / vol_avg

    ma = close.rolling(ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["two_bar_drop"] = two_bar_drop
    out["drop_threshold"] = drop_threshold
    out["bar1_down"] = bar1_down
    out["bar2_down"] = bar2_down
    out["ma"] = ma
    return out


def generate_signals(df, drop_k, atr_n, vol_mult, ma_n, hold_max):
    ind = indicators(df, drop_k, atr_n, vol_mult, ma_n, hold_max)
    close = df["close"]

    setup = (
        ind["bar1_down"]
        & ind["bar2_down"]
        & (ind["two_bar_drop"] > ind["drop_threshold"])
        & (ind["vol_ratio"] > vol_mult)
    )

    entries = setup.shift(1).fillna(False).astype(bool)

    above_ma = close > ind["ma"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_arr = entries.to_numpy()
    above_ma_arr = above_ma.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if above_ma_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits