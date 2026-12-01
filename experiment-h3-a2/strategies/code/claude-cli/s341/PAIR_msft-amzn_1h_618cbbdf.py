import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "drift_max": (0.5, 3.0, "float"),
}


def indicators(df_a, df_b, ma_len, z_in, z_out, z_stop, drift_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_r = np.log(close_a) - np.log(close_b)

    ma = log_r.rolling(window=ma_len, min_periods=ma_len).mean()
    sd = log_r.rolling(window=ma_len, min_periods=ma_len).std()

    z = (log_r - ma) / sd

    ma_prev = ma.shift(ma_len)
    drift = (ma - ma_prev) / sd

    out = pd.DataFrame(index=df_a.index)
    out["log_r"] = log_r
    out["ma"] = ma
    out["sd"] = sd
    out["z"] = z
    out["ma_prev"] = ma_prev
    out["drift"] = drift

    return out


def generate_signals(df_a, df_b, ma_len, z_in, z_out, z_stop, drift_max):
    ind = indicators(df_a, df_b, ma_len, z_in, z_out, z_stop, drift_max)

    z = ind["z"]
    drift = ind["drift"]

    valid = z.notna() & drift.notna()
    no_drift = drift.abs() <= drift_max

    entradas_largo = valid & no_drift & (z < -z_in)
    entradas_corto = valid & no_drift & (z > z_in)

    salidas_largo = valid & ((z.abs() < z_out) | (z.abs() > z_stop))
    salidas_corto = salidas_largo.copy()

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto