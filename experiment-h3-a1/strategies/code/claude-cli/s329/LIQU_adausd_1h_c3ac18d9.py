import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (10, 60, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "drop_bars": (3, 20, "int"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, ma_len, k_sigma, drop_bars, vol_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(ma_len).mean()
    ret1 = close.pct_change()
    sigma = ret1.rolling(ma_len).std()
    lower_band = ma - k_sigma * sigma * close

    drop_ret = close.pct_change(drop_bars)
    drop_rank = drop_ret.rolling(500, min_periods=50).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    vol_ma = volume.rolling(100).mean()
    vol_ratio = volume / vol_ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sigma"] = sigma
    out["lower_band"] = lower_band
    out["drop_ret"] = drop_ret
    out["drop_rank"] = drop_rank
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, ma_len, k_sigma, drop_bars, vol_mult, hold_max):
    ind = indicators(df, ma_len, k_sigma, drop_bars, vol_mult, hold_max)
    close = df["close"]

    below_band = close < ind["lower_band"]
    capitulation_drop = (ind["drop_ret"] < 0) & (ind["drop_rank"] <= 0.10)
    forced_volume = ind["vol_ratio"] > vol_mult

    entries = (below_band & capitulation_drop & forced_volume).fillna(False)

    recovered = close >= ind["ma"]
    recovered = recovered.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if recovered.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
        if not in_position and entries.iloc[i]:
            in_position = True
            entry_idx = i

    return entries, exits