import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "acc_n": (2, 30, "int"),
    "lookback": (20, 150, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _normalized_return(close, acc_n, vol_n):
    log_close = np.log(close)
    log_ret = log_close.diff()
    vol = log_ret.rolling(vol_n).std()
    acc_ret = log_close - log_close.shift(acc_n)
    return acc_ret / vol


def indicators(df_a, df_b, vol_n, acc_n, lookback, entry_z, hold_max):
    r_au = _normalized_return(df_a["close"], acc_n, vol_n)
    r_ag = _normalized_return(df_b["close"], acc_n, vol_n)

    d = r_ag - r_au
    media = d.rolling(lookback).mean()
    desv = d.rolling(lookback).std()
    z = (d - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["r_au"] = r_au
    out["r_ag"] = r_ag
    out["d"] = d
    out["media_d"] = media
    out["desv_d"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, vol_n, acc_n, lookback, entry_z, hold_max):
    ind = indicators(df_a, df_b, vol_n, acc_n, lookback, entry_z, hold_max)
    z = ind["z"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    exit_z = entry_z / 2.0

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        if position == 0:
            if zi < -entry_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > entry_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto