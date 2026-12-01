import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_lookback": (20, 200, "int"),
    "rango_mult": (1.5, 4.0, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "hold_max": (2, 10, "int"),
}


def indicators(df, atr_lookback, rango_mult, vol_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    tr_mean = true_range.rolling(atr_lookback, min_periods=atr_lookback).mean()
    vol_mean = volume.rolling(atr_lookback, min_periods=atr_lookback).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    bar_return = close - prev_close

    tr_ratio = true_range / tr_mean
    vol_ratio = volume / vol_mean

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["tr_mean"] = tr_mean
    out["tr_ratio"] = tr_ratio
    out["volume"] = volume
    out["vol_mean"] = vol_mean
    out["vol_ratio"] = vol_ratio
    out["close_position"] = close_position
    out["bar_return"] = bar_return
    out["bar_midpoint"] = (high + low) / 2.0

    return out


def generate_signals(df, atr_lookback, rango_mult, vol_mult, hold_max):
    ind = indicators(df, atr_lookback, rango_mult, vol_mult, hold_max)

    condition_range = ind["tr_ratio"] > rango_mult
    condition_volume = ind["vol_ratio"] > vol_mult
    condition_close_low = ind["close_position"] < (1.0 / 3.0)
    condition_negative_return = ind["bar_return"] < 0

    entry_signal = (
        condition_range
        & condition_volume
        & condition_close_low
        & condition_negative_return
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    midpoint = ind["bar_midpoint"].values
    entry_arr = entry_signal.values

    in_position = False
    entry_idx = -1
    entry_mid = np.nan

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_mid = midpoint[i]
        else:
            bars_held = i - entry_idx
            exit_now = (close[i] > entry_mid) or (bars_held >= hold_max)
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_mid = np.nan

    return entries, exits