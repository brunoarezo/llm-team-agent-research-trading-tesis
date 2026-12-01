import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_mult": (1.3, 3.5, "float"),
    "vol_lookback": (10, 60, "int"),
    "caida_lookback": (5, 30, "int"),
    "ma_salida": (5, 30, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, vol_mult, vol_lookback, caida_lookback, ma_salida, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    vol_median = volume.rolling(vol_lookback, min_periods=vol_lookback).median()
    vol_ratio = volume / vol_median

    bar_return = close.pct_change()

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    prior_low = low.shift(1).rolling(caida_lookback, min_periods=caida_lookback).min()

    ma_salida_line = close.rolling(ma_salida, min_periods=ma_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["vol_ratio"] = vol_ratio
    out["bar_return"] = bar_return
    out["close_pos"] = close_pos
    out["prior_low"] = prior_low
    out["ma_salida"] = ma_salida_line

    return out


def generate_signals(df, vol_mult, vol_lookback, caida_lookback, ma_salida, hold_max):
    close = df["close"]

    ind = indicators(df, vol_mult, vol_lookback, caida_lookback, ma_salida, hold_max)

    cond_vol = ind["vol_ratio"] > vol_mult
    cond_return_neg = ind["bar_return"] < 0
    cond_close_bajo = ind["close_pos"] < 0.33
    cond_bajo_minimo = close < ind["prior_low"]

    entries = (cond_vol & cond_return_neg & cond_close_bajo & cond_bajo_minimo).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    above_ma = (close > ind["ma_salida"]).fillna(False)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if above_ma.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False

        if not in_position and entries.iloc[i]:
            in_position = True
            entry_idx = i

    return entries, exits