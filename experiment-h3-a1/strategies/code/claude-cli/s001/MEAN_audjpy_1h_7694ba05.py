import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N": (10, 40, "int"),
    "k": (0.05, 0.45, "float"),
    "k_stop": (0.5, 2.5, "float"),
    "H": (3, 13, "int"),
    "vol_mult": (0.5, 1.5, "float"),
}


def indicators(df, N, k, k_stop, H, vol_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(N, min_periods=N).mean()
    range_low = low.shift(1).rolling(N, min_periods=N).min()
    sma = close.rolling(N, min_periods=N).mean()
    median_vol = volume.shift(1).rolling(N, min_periods=N).median()

    extension_threshold = range_low - k * atr
    stop_distance = k_stop * atr
    vol_ratio = volume / median_vol

    out = pd.DataFrame(
        {
            "atr": atr,
            "range_low": range_low,
            "sma": sma,
            "median_vol": median_vol,
            "vol_ratio": vol_ratio,
            "extension_threshold": extension_threshold,
            "stop_distance": stop_distance,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, k, k_stop, H, vol_mult):
    ind = indicators(df, N, k, k_stop, H, vol_mult)

    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    hour = pd.Series(df.index.hour, index=df.index)
    session_ok = (hour >= 0) & (hour < 7)

    extension_cond = (close < ind["extension_threshold"]) & session_ok
    vol_ok = volume > (ind["median_vol"] * vol_mult)
    ext_signal = (extension_cond & vol_ok).fillna(False)

    confirm_cond = close > open_

    entries = (ext_signal.shift(1).fillna(False)) & confirm_cond
    entries = entries.fillna(False)

    entry_flag = entries.astype(int)
    grp = entry_flag.cumsum()
    bars_since_entry = df.groupby(grp).cumcount()
    has_entered = grp > 0
    bars_since_entry = bars_since_entry.where(has_entered, other=-1)

    entry_price = close.where(entries).ffill()

    sma_recover = close > ind["sma"]
    stop_cond = close < (entry_price - ind["stop_distance"])
    time_cond = bars_since_entry >= H

    exits = (sma_recover | stop_cond | time_cond) & has_entered
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits