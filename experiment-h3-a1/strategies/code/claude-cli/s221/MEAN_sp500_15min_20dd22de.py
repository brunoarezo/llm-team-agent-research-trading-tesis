import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "k": (1.0, 4.0, "float"),
    "mult": (1.2, 4.0, "float"),
    "hold_max": (2, 30, "int"),
}


def indicators(df, vol_n, k, mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()

    ret_std = ret.rolling(vol_n).std()
    vol_mean = volume.rolling(vol_n).mean()
    close_ma = close.rolling(vol_n).mean()

    threshold = -k * ret_std

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["threshold"] = threshold
    out["volume_mean"] = vol_mean
    out["volume_ratio"] = volume / vol_mean
    out["close_ma"] = close_ma
    out["below_ma"] = close < close_ma
    out["extreme_drop"] = ret < threshold
    out["tick_spike"] = volume > (mult * vol_mean)

    return out


def generate_signals(df, vol_n, k, mult, hold_max):
    close = df["close"]
    volume = df["volume"]
    n = len(df)

    ret = close.pct_change()
    ret_std = ret.rolling(vol_n).std()
    vol_mean = volume.rolling(vol_n).mean()
    close_ma = close.rolling(vol_n).mean()

    threshold = -k * ret_std

    entry_condition = (
        (ret < threshold)
        & (volume > mult * vol_mean)
        & (close < close_ma)
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    entry_cond_vals = entry_condition.values

    in_position = False
    bars_held = 0
    reference_close = np.nan  # close de la barra anterior a la entrada

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_vals[i] > reference_close or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                reference_close = np.nan
            continue

        if entry_cond_vals[i] and i >= 1:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            reference_close = close_vals[i - 1]

    return entries, exits