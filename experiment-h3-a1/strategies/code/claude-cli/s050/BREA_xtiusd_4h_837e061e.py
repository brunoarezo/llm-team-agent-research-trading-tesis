import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (10, 60, "int"),
    "M": (5, 40, "int"),
    "vol_mult": (1.1, 3.0, "float"),
    "atr_mult": (1.5, 6.0, "float"),
    "atr_period": (7, 28, "int"),
}


def indicators(df, N, M, vol_mult, atr_mult, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    donchian_high_entry = prev_high.rolling(window=N, min_periods=N).max()
    donchian_low_exit = prev_low.rolling(window=M, min_periods=M).min()

    vol_avg = volume.shift(1).rolling(window=N, min_periods=N).mean()
    vol_ratio = volume / vol_avg

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high_entry
    out["donchian_low_exit"] = donchian_low_exit
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    return out


def generate_signals(df, N, M, vol_mult, atr_mult, atr_period):
    ind = indicators(df, N, M, vol_mult, atr_mult, atr_period)
    close = df["close"]

    breakout = close > ind["donchian_high_entry"]
    activity = ind["vol_ratio"] > vol_mult
    entries = (breakout & activity).fillna(False)

    entry_price = close.where(entries).ffill()
    entry_atr = ind["atr"].where(entries).ffill()
    stop_level = entry_price - atr_mult * entry_atr

    channel_exit = close < ind["donchian_low_exit"]
    stop_exit = close < stop_level

    exits = (channel_exit | stop_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits