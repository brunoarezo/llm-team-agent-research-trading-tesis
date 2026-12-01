import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "c": (2, 6, "int"),
    "n": (10, 60, "int"),
    "s": (5, 40, "int"),
    "h": (2, 20, "int"),
}


def indicators(df, c, n, s, h):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    is_up_bar = (close > open_).astype(float)
    up_streak = is_up_bar.rolling(window=c, min_periods=c).sum()
    all_up_c = (up_streak == c).astype(float)

    vol_median_n = volume.rolling(window=n, min_periods=n).median()
    vol_above_median = (volume > vol_median_n).astype(float)

    ma_s = close.rolling(window=s, min_periods=s).mean()
    close_above_ma = (close > ma_s).astype(float)

    is_down_bar = (close < open_).astype(float)

    out = pd.DataFrame(index=df.index)
    out["is_up_bar"] = is_up_bar
    out["up_streak"] = up_streak
    out["all_up_c"] = all_up_c
    out["vol_median_n"] = vol_median_n
    out["vol_above_median"] = vol_above_median
    out["ma_s"] = ma_s
    out["close_above_ma"] = close_above_ma
    out["is_down_bar"] = is_down_bar
    return out


def generate_signals(df, c, n, s, h):
    ind = indicators(df, c, n, s, h)

    entries_raw = (
        (ind["all_up_c"] == 1.0)
        & (ind["vol_above_median"] == 1.0)
        & (ind["close_above_ma"] == 1.0)
    )
    entries_raw = entries_raw.fillna(False)

    down_bar = ind["is_down_bar"].fillna(0.0) == 1.0

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = entries_raw.to_numpy()
    down_arr = down_bar.to_numpy()
    entries_out = np.zeros(n_bars, dtype=bool)
    exits_out = np.zeros(n_bars, dtype=bool)

    for i in range(n_bars):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if down_arr[i] or bars_in_position >= h:
                exits_out[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits