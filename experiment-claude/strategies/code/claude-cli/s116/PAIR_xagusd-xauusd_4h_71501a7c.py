import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "win": (20, 80, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.2, "float"),
    "att_n": (2, 12, "int"),
    "min_disloc": (0.005, 0.05, "float"),
}


def indicators(df_a, df_b, win, z_entry, z_exit, att_n, min_disloc):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    s = log_b - log_a

    mean_s = s.rolling(window=win, min_periods=win).mean()
    d = s - mean_s
    std_d = d.rolling(window=win, min_periods=win).std()
    z = d / std_d

    r_b = log_b - log_b.shift(att_n)
    r_a = log_a - log_a.shift(att_n)

    atribucion_b = r_b.abs() > r_a.abs()

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["mean_s"] = mean_s
    out["d"] = d
    out["std_d"] = std_d
    out["z"] = z
    out["r_b"] = r_b
    out["r_a"] = r_a
    out["atribucion_b"] = atribucion_b
    out["min_disloc"] = min_disloc
    out["z_entry"] = z_entry
    out["z_exit"] = z_exit

    return out


def generate_signals(df_a, df_b, win, z_entry, z_exit, att_n, min_disloc):
    ind = indicators(df_a, df_b, win, z_entry, z_exit, att_n, min_disloc)

    z = ind["z"]
    d = ind["d"]
    r_b = ind["r_b"]
    r_a = ind["r_a"]
    atribucion_b = ind["atribucion_b"]

    valid = z.notna() & d.notna() & r_b.notna() & r_a.notna()

    disloc_ok = d.abs() > min_disloc

    # SPREAD BARATO -> largo del spread (comprar B=xagusd, vender A=xauusd)
    entradas_largo = (
        valid
        & disloc_ok
        & (z < -z_entry)
        & atribucion_b
        & (r_b < 0)
    ).fillna(False)

    # SPREAD CARO -> corto del spread (vender B=xagusd, comprar A=xauusd)
    entradas_corto = (
        valid
        & disloc_ok
        & (z > z_entry)
        & atribucion_b
        & (r_b > 0)
    ).fillna(False)

    # Asegurar exclusividad (por construcción ya lo son, pero se refuerza)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = (z > -z_exit).fillna(False)
    salidas_corto = (z < z_exit).fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto