import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_lookback": (10, 60, "int"),
    "caida_barras": (2, 12, "int"),
    "caida_z": (0.5, 3.0, "float"),
    "act_lookback": (20, 120, "int"),
    "act_pct": (0.6, 0.95, "float"),
}


def indicators(df, vol_lookback, caida_barras, caida_z, act_lookback, act_pct):
    close = df["close"]
    volume = df["volume"]

    ret = close / close.shift(1) - 1
    vol = ret.rolling(vol_lookback).std()

    caida_barras_i = int(round(caida_barras))
    denom = vol * np.sqrt(caida_barras_i)
    denom = denom.replace(0.0, np.nan)
    caida = (close / close.shift(caida_barras_i) - 1) / denom

    act_lookback_i = int(round(act_lookback))

    def _pct_rank(window):
        w = window.values
        last = w[-1]
        return (w <= last).sum() / len(w)

    act_percentil = volume.rolling(act_lookback_i).apply(_pct_rank, raw=False)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol"] = vol
    out["caida"] = caida
    out["act_percentil"] = act_percentil
    return out


def generate_signals(df, vol_lookback, caida_barras, caida_z, act_lookback, act_pct):
    ind = indicators(df, vol_lookback, caida_barras, caida_z, act_lookback, act_pct)
    close = df["close"]

    caida = ind["caida"]
    act_percentil = ind["act_percentil"]

    entries = (caida < -caida_z) & (act_percentil > act_pct)
    entries = entries.fillna(False)

    hold_max = 20
    close_prev_entry = close.shift(1)

    exits = pd.Series(False, index=df.index)
    in_position = False
    entry_ref_close = np.nan
    bars_held = 0

    entries_arr = entries.values
    close_arr = close.values
    close_prev_entry_arr = close_prev_entry.values
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if close_arr[i] > entry_ref_close or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                entry_ref_close = np.nan
                bars_held = 0
        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_ref_close = close_prev_entry_arr[i]
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits