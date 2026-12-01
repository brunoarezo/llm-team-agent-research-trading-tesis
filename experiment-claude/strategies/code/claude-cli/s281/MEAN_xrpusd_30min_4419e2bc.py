import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras": (3, 12, "int"),
    "k_atr": (1.0, 4.0, "float"),
    "atr_n": (7, 30, "int"),
    "mult_tics": (1.5, 5.0, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, n_barras, k_atr, atr_n, mult_tics, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    ret_n = close - close.shift(n_barras)
    ret_n_atr = ret_n / atr.replace(0, np.nan)

    vol_median_96 = volume.rolling(96, min_periods=96).median()
    tick_ratio = volume / vol_median_96.replace(0, np.nan)

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    sma_exit = close.rolling(n_barras * 2, min_periods=n_barras * 2).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_n_atr"] = ret_n_atr
    out["tick_ratio"] = tick_ratio
    out["close_pos_in_range"] = close_pos_in_range
    out["sma_exit"] = sma_exit
    return out


def generate_signals(df, n_barras, k_atr, atr_n, mult_tics, hold_max):
    ind = indicators(df, n_barras, k_atr, atr_n, mult_tics, hold_max)
    close = df["close"]

    cond_drop = ind["ret_n_atr"] <= -k_atr
    cond_tics = ind["tick_ratio"] >= mult_tics
    cond_lower_third = ind["close_pos_in_range"] <= (1.0 / 3.0)

    raw_entry = cond_drop & cond_tics & cond_lower_third
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    sma_exit = ind["sma_exit"]

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            recovered = (not pd.isna(sma_exit.iloc[i])) and (close.iloc[i] > sma_exit.iloc[i])
            timed_out = bars_in_pos >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits