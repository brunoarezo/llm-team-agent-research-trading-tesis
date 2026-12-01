import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (20, 120, "int"),
    "k": (0.5, 3.0, "float"),
    "m": (2, 10, "int"),
    "ratio_v": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n, k, m, ratio_v, hold_max):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(window=n, min_periods=n).mean()
    sd = close.rolling(window=n, min_periods=n).std(ddof=0)
    lower_band = ma - k * sd

    vol_ma = volume.rolling(window=n, min_periods=n).mean()
    volume_ratio = volume / vol_ma

    close_diff = close.diff()
    down_tick = (close_diff < 0).astype(float)
    descending_m = down_tick.rolling(window=m - 1, min_periods=m - 1).sum() == (m - 1)

    cum_ret_m = close / close.shift(m) - 1.0

    below_band = close < lower_band
    down_condition = descending_m.fillna(False) | (cum_ret_m < 0).fillna(False)
    volume_expansion = volume > (ratio_v * vol_ma)

    entry_raw = below_band.fillna(False) & down_condition & volume_expansion.fillna(False)
    exit_ma_cross = close >= ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["vol_ma"] = vol_ma
    out["volume_ratio"] = volume_ratio
    out["cum_ret_m"] = cum_ret_m
    out["descending_m"] = descending_m.astype(float)
    out["entry_raw"] = entry_raw.astype(float)
    out["exit_ma_cross"] = exit_ma_cross.astype(float)
    return out


def generate_signals(df, n, k, m, ratio_v, hold_max):
    ind = indicators(df, n, k, m, ratio_v, hold_max)

    entry_raw = ind["entry_raw"].fillna(0.0).to_numpy() > 0.5
    exit_cross = ind["exit_ma_cross"].fillna(0.0).to_numpy() > 0.5

    n_bars = len(df)
    entries_list = [False] * n_bars
    exits_list = [False] * n_bars

    in_position = False
    bars_held = 0

    for i in range(n_bars):
        if not in_position:
            if entry_raw[i]:
                entries_list[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_cross[i] or bars_held >= hold_max:
                exits_list[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_list, index=df.index, dtype=bool)
    exits = pd.Series(exits_list, index=df.index, dtype=bool)
    return entries, exits