import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lb": (10, 60, "int"),
    "z_n": (60, 300, "int"),
    "z_in": (1.0, 2.5, "float"),
    "z_out": (0.1, 1.0, "float"),
    "vol_k": (1.2, 2.5, "float"),
}


def indicators(df_a, df_b, lb, z_n, z_in, z_out, vol_k):
    lb = int(lb)
    z_n = int(z_n)

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a - log_a.shift(lb)
    ret_b = log_b - log_b.shift(lb)

    spread = ret_a - ret_b

    media = spread.rolling(window=z_n, min_periods=z_n).mean()
    desv = spread.rolling(window=z_n, min_periods=z_n).std()

    z = (spread - media) / desv.replace(0, np.nan)

    vol_ref = desv.rolling(window=z_n * 4, min_periods=z_n * 4).median()
    vol_ratio = desv / vol_ref.replace(0, np.nan)
    regimen_ok = vol_ratio <= vol_k

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_ratio"] = vol_ratio
    out["regimen_ok"] = regimen_ok

    return out


def generate_signals(df_a, df_b, lb, z_n, z_in, z_out, vol_k):
    ind = indicators(df_a, df_b, lb, z_n, z_in, z_out, vol_k)

    z = ind["z"]
    regimen_ok = ind["regimen_ok"].fillna(False)

    z_prev = z.shift(1)

    valid = z.notna() & z_prev.notna()

    entradas_largo = valid & regimen_ok & (z < -z_in) & (z_prev >= -z_in)
    entradas_corto = valid & regimen_ok & (z > z_in) & (z_prev <= z_in)

    salidas_largo = valid & (z >= -z_out) & (z_prev < -z_out)
    salidas_corto = valid & (z <= z_out) & (z_prev > z_out)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto