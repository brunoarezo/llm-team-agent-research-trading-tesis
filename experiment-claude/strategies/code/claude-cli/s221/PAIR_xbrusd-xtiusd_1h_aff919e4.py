import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (10, 60, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "disloc_n": (2, 12, "int"),
    "disloc_atr": (0.5, 3.0, "float"),
}


def indicators(df_a, df_b, z_n, z_in, z_out, disloc_n, disloc_atr):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    d = close_a - close_b
    media = d.rolling(z_n, min_periods=z_n).mean()
    desv = d.rolling(z_n, min_periods=z_n).std()
    z = (d - media) / desv.replace(0.0, np.nan)

    d_diff = d.diff(disloc_n)
    disloc_std = d.diff().rolling(disloc_n, min_periods=disloc_n).std()
    disloc_ratio = d_diff.abs() / disloc_std.replace(0.0, np.nan)
    disloc_ok = disloc_ratio > disloc_atr

    out = pd.DataFrame(index=idx)
    out["close_a"] = close_a
    out["close_b"] = close_b
    out["spread"] = d
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["disloc_ratio"] = disloc_ratio
    out["disloc_ok"] = disloc_ok

    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, disloc_n, disloc_atr):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, disloc_n, disloc_atr)
    z = ind["z"]
    disloc_ok = ind["disloc_ok"].fillna(False)

    z_stop = z_in + max(z_in, z_out)

    valid = z.notna()

    entradas_largo = (z < -z_in) & disloc_ok & valid
    entradas_corto = (z > z_in) & disloc_ok & valid

    salidas_largo = ((z > -z_out) | (z > z_stop)) & valid
    salidas_corto = ((z < z_out) | (z < -z_stop)) & valid

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto