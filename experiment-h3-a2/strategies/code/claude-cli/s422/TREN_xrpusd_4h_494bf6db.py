import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "umbral_z": (0.1, 1.5, "float"),
    "confirmacion": (2, 15, "int"),
    "hold_max": (20, 150, "int"),
}


def indicators(df, lookback, umbral_z, confirmacion, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    raw_momentum = close / close.shift(lookback) - 1
    vol = log_ret.rolling(lookback).std()

    z_signal = raw_momentum / vol.replace(0, np.nan)

    confirm_ret = close / close.shift(confirmacion) - 1

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "raw_momentum": raw_momentum,
            "vol": vol,
            "z_signal": z_signal,
            "confirm_ret": confirm_ret,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, umbral_z, confirmacion, hold_max):
    ind = indicators(df, lookback, umbral_z, confirmacion, hold_max)

    z_signal = ind["z_signal"].shift(1)
    confirm_ret = ind["confirm_ret"].shift(1)

    entry_cond = (z_signal > umbral_z) & (confirm_ret > 0)
    entry_cond = entry_cond.fillna(False)

    exit_signal_cond = (z_signal < 0).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    entry_vals = entry_cond.values
    exit_sig_vals = exit_signal_cond.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            if exit_sig_vals[i] or bars_since_entry >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0

    return entries, exits