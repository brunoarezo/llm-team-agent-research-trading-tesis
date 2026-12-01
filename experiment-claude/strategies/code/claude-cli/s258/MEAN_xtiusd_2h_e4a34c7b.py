import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 40, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, vol_n, k_sigma, vol_mult, hold_max):
    ret = df["close"].pct_change()
    ret_std = ret.rolling(vol_n, min_periods=vol_n).std()

    vol_ma = df["volume"].rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio = df["volume"] / vol_ma

    drop_threshold = -k_sigma * ret_std

    caida_confirmada = (ret < drop_threshold) & (vol_ratio > vol_mult)

    estabilizacion = df["close"] > df["open"]

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["drop_threshold"] = drop_threshold
    out["vol_ratio"] = vol_ratio
    out["caida_confirmada_prev"] = caida_confirmada
    out["estabilizacion"] = estabilizacion
    out["close_t_minus_2"] = df["close"].shift(2)

    return out


def generate_signals(df, vol_n, k_sigma, vol_mult, hold_max):
    ind = indicators(df, vol_n, k_sigma, vol_mult, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    caida_prev = ind["caida_confirmada_prev"].shift(1)
    estabilizacion = ind["estabilizacion"]

    entry_signal = (caida_prev.fillna(False)) & (estabilizacion.fillna(False))

    close = df["close"].values
    close_t_minus_2 = ind["close_t_minus_2"].values
    entry_signal_vals = entry_signal.values

    in_position = False
    entry_idx = -1
    recovery_level = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                recovery_level = close_t_minus_2[i]
        else:
            bars_held = i - entry_idx
            recovered = (not np.isnan(recovery_level)) and (close[i] > recovery_level)
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                recovery_level = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits