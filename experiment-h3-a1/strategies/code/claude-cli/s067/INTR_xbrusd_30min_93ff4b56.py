import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_period": (10, 40, "int"),
    "std_mult": (1.2, 3.2, "float"),
    "vol_mult": (1.2, 2.6, "float"),
    "quiet_ratio": (0.5, 1.0, "float"),
    "max_bars_hold": (4, 24, "int"),
}


def indicators(df, ma_period, std_mult, vol_mult, quiet_ratio, max_bars_hold):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(ma_period).mean()
    std = close.rolling(ma_period).std()
    lower_band = ma - std_mult * std

    vol_ma = volume.rolling(ma_period).mean()
    vol_ratio = volume / vol_ma

    quiet_lookback = 300
    tick_mean_recent = volume.rolling(ma_period).mean()
    tick_median_prev = volume.shift(ma_period).rolling(quiet_lookback).median()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["lower_band"] = lower_band
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["tick_mean_recent"] = tick_mean_recent
    out["tick_median_prev"] = tick_median_prev
    out["quiet_context"] = tick_mean_recent < (quiet_ratio * tick_median_prev)
    return out


def generate_signals(df, ma_period, std_mult, vol_mult, quiet_ratio, max_bars_hold):
    ind = indicators(df, ma_period, std_mult, vol_mult, quiet_ratio, max_bars_hold)
    close = df["close"]

    below_band = close < ind["lower_band"]
    pressure = ind["vol_ratio"] > vol_mult
    quiet_book = ind["quiet_context"]

    raw_entries = below_band & pressure & quiet_book
    raw_entries = raw_entries.fillna(False)

    recovered = close >= ind["ma"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if raw_entries.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if bool(recovered.iloc[i]) or bars_in_trade >= max_bars_hold:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits